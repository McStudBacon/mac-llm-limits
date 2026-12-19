"""Lossless EAGLE-3 speculative decoding runner plugin for the locked harness.

Plugs into harness via:
  --runner experiments/eagle3/runner.py:create_runner
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.generate import wired_limit
from mlx_lm.models.cache import KVCache, make_prompt_cache

HARNESS_DIR = Path(__file__).resolve().parents[2] / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from runner import AnswerResult, TimedGenResult, _make_eos_suppressor
from draft_model import load_eagle3_draft, target_forward_with_aux
from kernels import patch_model_for_fast_seq

DEFAULT_DRAFT_DIR = "models/eagle3_cache/zjcxy"


def _trim_cache(cache_list, num_tokens: int) -> None:
    if num_tokens <= 0:
        return
    for c in cache_list:
        c.trim(num_tokens)


class Eagle3Runner:
    """Lossless EAGLE-3 speculative decoding runner with custom small-M Metal verification."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        draft_model_id: Optional[str] = None,
        draft_dir: str = DEFAULT_DRAFT_DIR,
        draft_bits: Optional[int] = 4,
        num_draft_tokens: int = 3,
        kernel_dtype: str = "half",
        use_kernel: bool = True,
        aux_layers: Tuple[int, int, int] = (1, 17, 32),
        cat_order: str = "emb_hidden",
        residual_mode: str = "hidden",
        d2t_mode: str = "offset",
        conf_threshold: float = 0.85,
        conf_t1: float = 0.40,
        min_draft: int = 1,
        prefill_step_size: int = 2048,
    ):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.draft_model_id = draft_model_id or draft_dir
        self.draft_dir = draft_dir
        self.draft_bits = draft_bits
        self.num_draft_tokens = int(num_draft_tokens)
        self.kernel_dtype = kernel_dtype
        self.use_kernel = bool(use_kernel)
        self.aux_layers = tuple(int(x) for x in aux_layers)
        self.conf_threshold = float(conf_threshold)
        self.conf_t1 = float(conf_t1)
        self.min_draft = int(min_draft)
        self.prefill_step_size = int(prefill_step_size)

        load_kwargs: Dict[str, Any] = {}
        if adapter_path:
            load_kwargs["adapter_path"] = adapter_path
        self.model, self.tokenizer = mlx_lm.load(model_id, **load_kwargs)

        if self.use_kernel and self.num_draft_tokens >= 1:
            seq_lens = tuple(range(2, max(self.num_draft_tokens + 2, 9)))
            patch_model_for_fast_seq(
                self.model,
                seq_lens=seq_lens,
                dtype=self.kernel_dtype,
            )

        self.draft = load_eagle3_draft(
            draft_dir,
            draft_bits=draft_bits,
            aux_layers=self.aux_layers,
            cat_order=cat_order,
            residual_mode=residual_mode,
            d2t_mode=d2t_mode,
        )

        self._eos_ids = sorted({int(t) for t in (self.tokenizer.eos_token_ids or [])})
        self._eos_set = set(self._eos_ids)
        self._eos_suppressor = _make_eos_suppressor(self._eos_ids)

        # Build draft-vocab EOS mask for stop_on_eos=False
        eos_arr = mx.zeros((int(self.draft.draft_to_target.shape[0]),), dtype=mx.bool_)
        for eid in self._eos_ids:
            eos_arr = eos_arr | (self.draft.draft_to_target == eid)
        mx.eval(eos_arr)
        self._draft_eos_mask = eos_arr

        # Diagnostics
        self.total_verify_steps = 0
        self.total_accepted_with_bonus = 0
        self.total_gen_tokens = 0
        self.total_draft_sec = 0.0
        self.total_verify_sec = 0.0

    def reset_stats(self) -> None:
        self.total_verify_steps = 0
        self.total_accepted_with_bonus = 0
        self.total_gen_tokens = 0
        self.total_draft_sec = 0.0
        self.total_verify_sec = 0.0

    def get_stats(self) -> Dict[str, float]:
        steps = max(self.total_verify_steps, 1)
        return {
            "verify_steps": self.total_verify_steps,
            "mean_accept_len": self.total_accepted_with_bonus / steps,
            "draft_ms_per_step": 1000.0 * self.total_draft_sec / steps,
            "verify_ms_per_step": 1000.0 * self.total_verify_sec / steps,
            "total_gen_tokens": self.total_gen_tokens,
        }

    def format_chat(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))

    def _draft_pick(self, logits_1: mx.array, stop_on_eos: bool) -> Tuple[mx.array, Optional[mx.array]]:
        """Pick greedy draft token (in target vocab id) from [1, 1, V_draft] logits."""
        lg = logits_1[0, -1]
        if not stop_on_eos:
            lg = mx.where(self._draft_eos_mask, mx.array(-1e9, dtype=lg.dtype), lg)
        d_id = mx.argmax(lg, axis=-1)
        t_id = self.draft.map_draft_to_target(d_id)
        if self.conf_threshold > 0.0 or self.conf_t1 > 0.0:
            probs = mx.softmax(lg.astype(mx.float32), axis=-1)
            conf = probs[d_id]
            return t_id, conf
        return t_id, None

    def generate_timed(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        stop_on_eos: bool = True,
    ) -> TimedGenResult:
        mx.reset_peak_memory()
        n_prompt = len(prompt_tokens)
        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()

        if max_tokens <= 0 or n_prompt == 0:
            return TimedGenResult(
                text="",
                token_ids=[],
                prompt_tokens=n_prompt,
                gen_tokens=0,
                prefill_tps=0.0,
                decode_tps=0.0,
                prefill_sec=0.0,
                decode_sec=0.0,
                peak_memory_gb=float(mx.get_peak_memory() / 1e9),
                finish_reason="empty",
            )

        target_cache = make_prompt_cache(self.model)
        draft_cache = KVCache()
        eos_set = self._eos_set if stop_on_eos else set()
        embed = self.model.model.embed_tokens

        text_parts: List[str] = []
        token_ids: List[int] = []
        finish_reason = "length"
        n_gen = 0
        prompt_time = 0.0
        prompt_tps = 0.0

        def _emit(tok_id: int) -> bool:
            nonlocal n_gen, finish_reason
            n_gen += 1
            if tok_id in eos_set:
                finish_reason = "stop"
                return True
            detokenizer.add_token(tok_id)
            token_ids.append(tok_id)
            seg = detokenizer.last_segment
            if seg:
                text_parts.append(seg)
            if n_gen >= max_tokens:
                finish_reason = "length"
                return True
            return False

        with wired_limit(self.model):
            # --- 1. Target Prefill + Draft Prefill ---
            tic = time.perf_counter()
            x_prompt = mx.array([prompt_tokens], dtype=mx.int32)
            if n_prompt <= self.prefill_step_size:
                t_logits, h_aux = target_forward_with_aux(
                    self.model, x_prompt, cache=target_cache, aux_layers=self.aux_layers
                )
            else:
                aux_chunks = []
                for start in range(0, n_prompt, self.prefill_step_size):
                    chunk = x_prompt[:, start : start + self.prefill_step_size]
                    t_logits, h_c = target_forward_with_aux(
                        self.model, chunk, cache=target_cache, aux_layers=self.aux_layers
                    )
                    mx.eval(h_c, [c.state for c in target_cache])
                    aux_chunks.append(h_c)
                h_aux = mx.concatenate(aux_chunks, axis=1)

            last_lg = t_logits[0, -1]
            if not stop_on_eos and self._eos_suppressor is not None:
                last_lg = self._eos_suppressor(x_prompt[0], last_lg)
            t0_arr = mx.argmax(last_lg, axis=-1)

            # Draft prefill: pair h_aux[0..n-1] with prompt[1:] + [t_0]
            draft_in = mx.concatenate([x_prompt[:, 1:], t0_arr.reshape(1, 1)], axis=1)
            d_emb = embed(draft_in)
            d_logits, d_h = self.draft.forward_step(d_emb, h_aux, cache=draft_cache, is_first=True)
            d1_arr, conf1_arr = self._draft_pick(d_logits[:, -1:], stop_on_eos=stop_on_eos)
            d_h_last = d_h[:, -1:]
            mx.eval(t0_arr, d1_arr, d_h_last)
            if conf1_arr is not None:
                mx.eval(conf1_arr)

            t0 = int(t0_arr.item())
            prompt_time = time.perf_counter() - tic
            prompt_tps = n_prompt / prompt_time if prompt_time > 0 else 0.0
            tic_decode = time.perf_counter()

            # Emit first target token t_0
            done = _emit(t0)
            prev_draft_tok = d1_arr
            prev_draft_conf = conf1_arr
            prev_draft_h = d_h_last

            # --- 2. Speculative Decode Loop ---
            while not done:
                remaining = max_tokens - n_gen
                k_max = min(self.num_draft_tokens, remaining)
                if k_max <= 0:
                    break

                td0 = time.perf_counter()
                l_draft_synced = draft_cache.offset
                draft_tok_arrs: List[mx.array] = []
                cur_tok = prev_draft_tok
                cur_h = prev_draft_h

                if self.conf_t1 > 0.0 and prev_draft_conf is not None and float(prev_draft_conf.item()) < self.conf_t1:
                    # Skip drafting entirely: run exact stock T=1 verify (16.2 ms)
                    k_step = 0
                else:
                    draft_tok_arrs = [prev_draft_tok]
                    if self.conf_threshold > 0.0:
                        # Dynamic early exit on draft confidence
                        if prev_draft_conf is not None and len(draft_tok_arrs) >= self.min_draft:
                            if float(prev_draft_conf.item()) < self.conf_threshold:
                                k_max = 1
                        for _ in range(1, k_max):
                            emb1 = embed(cur_tok.reshape(1, 1))
                            lg1, cur_h = self.draft.forward_step(emb1, cur_h, cache=draft_cache, is_first=False)
                            cur_tok, c_arr = self._draft_pick(lg1, stop_on_eos=stop_on_eos)
                            draft_tok_arrs.append(cur_tok)
                            mx.eval(cur_tok, c_arr, cur_h)
                            if len(draft_tok_arrs) >= self.min_draft and float(c_arr.item()) < self.conf_threshold:
                                break
                    else:
                        # Zero-host-sync static chain!
                        for _ in range(1, k_max):
                            emb1 = embed(cur_tok.reshape(1, 1))
                            lg1, cur_h = self.draft.forward_step(emb1, cur_h, cache=draft_cache, is_first=False)
                            cur_tok, _ = self._draft_pick(lg1, stop_on_eos=stop_on_eos)
                            draft_tok_arrs.append(cur_tok)
                    k_step = len(draft_tok_arrs)

                t0_vec = mx.array([[t0]], dtype=mx.int32)
                if k_step > 0:
                    draft_vec = mx.stack(draft_tok_arrs, axis=0).reshape(1, k_step)
                    verify_ids = mx.concatenate([t0_vec, draft_vec], axis=1)  # [1, k_step + 1]
                else:
                    draft_vec = None
                    verify_ids = t0_vec
                td1 = time.perf_counter()

                # Target verify (runs inside single GPU graph with draft chain when conf_threshold==0!)
                v_logits, v_h_aux = target_forward_with_aux(
                    self.model, verify_ids, cache=target_cache, aux_layers=self.aux_layers
                )
                if not stop_on_eos and self._eos_suppressor is not None:
                    v_lg = v_logits[0]
                    v_lg = self._eos_suppressor(verify_ids[0], v_lg)
                    v_toks_arr = mx.argmax(v_lg, axis=-1)
                else:
                    v_toks_arr = mx.argmax(v_logits[0], axis=-1)

                if draft_vec is not None:
                    mx.eval(draft_vec, v_toks_arr, v_h_aux)
                    draft_list = draft_vec[0].tolist()
                else:
                    mx.eval(v_toks_arr, v_h_aux)
                    draft_list = []
                tv1 = time.perf_counter()

                v_list = v_toks_arr.tolist()

                a = 0
                while a < k_step and draft_list[a] == v_list[a]:
                    a += 1

                # Diagnostics
                self.total_verify_steps += 1
                self.total_accepted_with_bonus += a + 1
                self.total_draft_sec += td1 - td0
                self.total_verify_sec += tv1 - td1

                # Emit accepted draft tokens + bonus target token
                accepted = draft_list[:a] + [v_list[a]]
                for tid in accepted:
                    done = _emit(tid)
                    if done:
                        break

                # Rewind caches to accepted boundary
                _trim_cache(target_cache, k_step - a)
                if draft_cache.offset > l_draft_synced:
                    draft_cache.trim(draft_cache.offset - l_draft_synced)

                if done:
                    break

                # Draft extend on accepted sequence [d_1..d_a, t_next] using TRUE target h_aux[0..a]
                t_next = v_list[a]
                ext_ids = mx.array([accepted], dtype=mx.int32)
                ext_emb = embed(ext_ids)
                ext_h_aux = v_h_aux[:, : a + 1, :]
                d_logits, d_h = self.draft.forward_step(
                    ext_emb, ext_h_aux, cache=draft_cache, is_first=True
                )
                prev_draft_tok, prev_draft_conf = self._draft_pick(d_logits[:, -1:], stop_on_eos=stop_on_eos)
                prev_draft_h = d_h[:, -1:]
                t0 = t_next

            detokenizer.finalize()
            seg = detokenizer.last_segment
            if seg:
                text_parts.append(seg)
            decode_sec = time.perf_counter() - tic_decode

        self.total_gen_tokens += n_gen
        peak_memory_gb = float(mx.get_peak_memory() / 1e9)
        decode_tps = n_gen / decode_sec if decode_sec > 0 else 0.0

        return TimedGenResult(
            text="".join(text_parts),
            token_ids=token_ids,
            prompt_tokens=n_prompt,
            gen_tokens=n_gen,
            prefill_tps=prompt_tps,
            decode_tps=decode_tps,
            prefill_sec=prompt_time,
            decode_sec=decode_sec,
            peak_memory_gb=peak_memory_gb,
            finish_reason=finish_reason,
        )

    def generate_answer(
        self,
        prompt: str,
        max_tokens: int,
        category: str = "math",
    ) -> AnswerResult:
        formatted = self.format_chat(prompt)
        prompt_tokens = self.encode(formatted, add_special_tokens=False)
        t0 = time.perf_counter()
        res = self.generate_timed(prompt_tokens, max_tokens=max_tokens, stop_on_eos=True)
        latency_sec = time.perf_counter() - t0
        return AnswerResult(
            text=res.text,
            token_ids=res.token_ids,
            latency_sec=latency_sec,
            gen_tokens=res.gen_tokens,
        )

    def forward_logits(self, token_ids: List[int]) -> mx.array:
        x = mx.array([token_ids], dtype=mx.int32)
        logits = self.model(x)[0]
        mx.eval(logits)
        return logits

    def next_token_logits(self, token_ids: List[int]) -> mx.array:
        # Always use exact stock single-token / prefill path
        x = mx.array([token_ids], dtype=mx.int32)
        logits = self.model(x)[0, -1]
        mx.eval(logits)
        return logits

    def chunk_nll(self, token_ids: List[int]) -> Tuple[float, int]:
        if len(token_ids) < 2:
            return 0.0, 0
        logits = self.forward_logits(token_ids)
        targets = mx.array(token_ids[1:], dtype=mx.int32)
        loss = nn.losses.cross_entropy(
            logits[:-1].astype(mx.float32),
            targets,
            reduction="sum",
        )
        mx.eval(loss)
        return float(loss.item()), len(token_ids) - 1


def create_runner(
    model_id: str,
    adapter_path: Optional[str] = None,
    draft_model_id: Optional[str] = None,
    **kwargs,
) -> Eagle3Runner:
    return Eagle3Runner(
        model_id=model_id,
        adapter_path=adapter_path,
        draft_model_id=draft_model_id,
        **kwargs,
    )
