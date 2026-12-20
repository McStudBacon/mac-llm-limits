"""Reusable resident NVFP4 + short-block DFlash-2 backend for external harnesses (e.g. Blender).

Exposes:
- MuseGlimmerNVFP4Backend.make_prefix_cache(prefix_ids) -> state
- MuseGlimmerNVFP4Backend.clone_cache(state) -> state
- MuseGlimmerNVFP4Backend.cache_offset(state) -> int
- MuseGlimmerNVFP4Backend.try_trim_cache(state, drop) -> bool
- MuseGlimmerNVFP4Backend.generate(ids, start_idx, state, max_tokens, temp) -> (text, cached_ids, new_state, gen_tps, finish_reason)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm.generate import generation_stream, wired_limit
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from dflash2 import clone_draft_cache, load_dflash2_nvfp4  # noqa: E402
from model import clone_target_cache, load_muse_glimmer_nvfp4  # noqa: E402
from nvfp4_kernels import patch_nvfp4_fast_seq  # noqa: E402

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
ASSISTANT_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
ASSISTANT_ALLOW = [
    "config.json",
    "hf_quant_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "README.md",
]
EOS_IDS = {200001, 200008}


def _resolve_model_dir(repo_id: str = REPO_ID) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            ignore_patterns=["model-00005-of-00005.safetensors"],
            local_files_only=True,
        )
    )


def _resolve_assistant_dir(repo_id: str = ASSISTANT_REPO_ID) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=ASSISTANT_ALLOW,
            local_files_only=True,
        )
    )


def _greedy_next_token(model, logits_2d: mx.array) -> int:
    idx = mx.argmax(logits_2d[0])
    tok_id = model.lm_head_keep_ids[idx] if model.lm_head_keep_ids is not None else idx
    return int(tok_id.item())


def _greedy_next_tokens_batch(model, logits_2d: mx.array) -> List[int]:
    idx = mx.argmax(logits_2d, axis=-1)
    tok_ids = model.lm_head_keep_ids[idx] if model.lm_head_keep_ids is not None else idx
    mx.eval(tok_ids)
    return [int(x) for x in tok_ids.tolist()]


def _sample_next_token(model, logits_2d: mx.array, temp: float) -> int:
    scaled = logits_2d[0].astype(mx.float32) / float(temp)
    idx = mx.random.categorical(scaled)
    tok_id = model.lm_head_keep_ids[idx] if model.lm_head_keep_ids is not None else idx
    return int(tok_id.item())


class MuseGlimmerNVFP4Backend:
    """Resident native MLX NVFP4 + short-block DFlash-2 inference engine."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        assistant_dir: Optional[str | Path] = None,
        fuse: bool = True,
        trim_lm_head: bool = True,
        use_dflash2: bool = True,
        verify_len: int = 4,
        prefill_step_size: int = 512,
        verbose: bool = True,
    ):
        self.verify_len = int(verify_len)
        self.prefill_step_size = int(prefill_step_size)
        self.use_dflash2 = bool(use_dflash2)

        mdir = Path(model_dir) if model_dir else _resolve_model_dir()
        self.tokenizer = AutoTokenizer.from_pretrained(str(mdir))
        jinja_path = mdir / "chat_template.jinja"
        if not self.tokenizer.chat_template and jinja_path.exists():
            self.tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")

        self.model = load_muse_glimmer_nvfp4(
            mdir,
            tokenizer=self.tokenizer,
            fuse_projections=fuse,
            trim_lm_head=trim_lm_head,
            verbose=verbose,
        )
        self.draft = None
        self._cap_set = None

        if self.use_dflash2:
            fast_lens = tuple(range(2, 13))
            n_t = patch_nvfp4_fast_seq(self.model, seq_lens=fast_lens)
            if verbose:
                print(f"Target patched {n_t} NVFP4Linears (M=2..12)", flush=True)
            adir = Path(assistant_dir) if assistant_dir else _resolve_assistant_dir()
            self.draft = load_dflash2_nvfp4(
                adir,
                fuse_projections=True,
                fast_seq_lens=fast_lens,
                verbose=verbose,
            )
            self._cap_set = set(self.draft.args.target_layer_ids)

    def make_empty_cache(self) -> Tuple[List[Any], Optional[List[Any]]]:
        tcache = self.model.make_cache(trimmable=True)
        dcache = self.draft.make_cache() if self.draft is not None else None
        return (tcache, dcache)

    def make_prefix_cache(self, prefix_ids: List[int]) -> Tuple[List[Any], Optional[List[Any]]]:
        tcache, dcache = self.make_empty_cache()
        if not prefix_ids:
            return (tcache, dcache)
        prompt = mx.array(prefix_ids, dtype=mx.int32)
        n_prompt = int(prompt.size)
        with wired_limit(self.model, [generation_stream]):
            with mx.stream(generation_stream):
                processed = 0
                while processed < n_prompt:
                    step = min(self.prefill_step_size, n_prompt - processed)
                    chunk = prompt[processed : processed + step][None]
                    if self.draft is not None:
                        _, cap_c = self.model.model(chunk, cache=tcache, capture_layers=self._cap_set)
                        ctx_proj = self.draft.project_context(cap_c)
                        self.draft.ingest_context(ctx_proj, dcache, ctx_start_pos=processed)
                        mx.eval(
                            [c.state for c in tcache],
                            [c.keys for c in dcache if c.keys is not None],
                            [c.values for c in dcache if c.values is not None],
                        )
                    else:
                        self.model.model(chunk, cache=tcache)
                        mx.eval([c.state for c in tcache])
                    processed += step
                    mx.clear_cache()
        return (tcache, dcache)

    def clone_cache(self, state: Tuple[List[Any], Optional[List[Any]]]) -> Tuple[List[Any], Optional[List[Any]]]:
        tcache, dcache = state
        return (
            clone_target_cache(tcache),
            clone_draft_cache(dcache) if dcache is not None else None,
        )

    def cache_offset(self, state: Optional[Tuple[List[Any], Optional[List[Any]]]]) -> int:
        if state is None:
            return -1
        tcache, dcache = state
        if not tcache:
            return -1
        off = int(tcache[0].offset)
        if any(int(c.offset) != off for c in tcache):
            return -1
        if dcache is not None and any(int(c.offset) != off for c in dcache):
            return -1
        return off

    def try_trim_cache(self, state: Tuple[List[Any], Optional[List[Any]]], drop: int) -> bool:
        if drop < 0:
            return False
        tcache, dcache = state
        if drop == 0:
            return True
        if any(int(c.offset) < drop for c in tcache):
            return False
        if dcache is not None and any(c.slid or int(c.offset) < drop for c in dcache):
            return False
        for c in tcache:
            c.trim(drop)
        if dcache is not None:
            for c in dcache:
                if c.trim(drop) < 0:
                    return False
        return True

    def generate(
        self,
        ids: List[int],
        start_idx: int,
        cache_state: Tuple[List[Any], Optional[List[Any]]],
        max_tokens: int = 2048,
        temp: float = 0.0,
    ) -> Tuple[str, List[int], Optional[Tuple[List[Any], Optional[List[Any]]]], float, str]:
        """Generate from ids[start_idx:] continuing cache_state.

        Returns (text, cached_ids, new_cache_state, gen_tps, finish_reason).
        For temp > 0, runs single-token sampling and returns new_cache_state=None.
        """
        tcache, dcache = cache_state
        n_total = len(ids)
        if start_idx >= n_total:
            raise ValueError(f"start_idx={start_idx} must be < len(ids)={n_total}")

        tail = mx.array(ids[start_idx:], dtype=mx.int32)
        n_tail = int(tail.size)
        token_ids: List[int] = []
        fed_tokens: List[int] = []
        finish_reason = "length"
        use_spec = (self.draft is not None and temp == 0.0)

        with wired_limit(self.model, [generation_stream]):
            with mx.stream(generation_stream):
                processed = 0
                last_h = None
                while processed < n_tail:
                    step = min(self.prefill_step_size, n_tail - processed)
                    chunk = tail[processed : processed + step][None]
                    if use_spec:
                        h_c, cap_c = self.model.model(chunk, cache=tcache, capture_layers=self._cap_set)
                        ctx_proj = self.draft.project_context(cap_c)
                        self.draft.ingest_context(ctx_proj, dcache, ctx_start_pos=start_idx + processed)
                        last_h = h_c[:, -1:, :]
                        mx.eval(
                            last_h,
                            [c.state for c in tcache],
                            [c.keys for c in dcache if c.keys is not None],
                            [c.values for c in dcache if c.values is not None],
                        )
                    else:
                        h_c = self.model.model(chunk, cache=tcache)
                        last_h = h_c[:, -1:, :]
                        mx.eval(last_h, [c.state for c in tcache])
                    processed += step
                    mx.clear_cache()

                logits0 = self.model.apply_lm_head(last_h, return_compact=True)[0]
                if temp == 0.0:
                    tok0 = _greedy_next_token(self.model, logits0)
                else:
                    tok0 = _sample_next_token(self.model, logits0, temp)

            tic_dec = time.perf_counter()
            n_gen = 1
            if tok0 in EOS_IDS:
                finish_reason = "stop"
            else:
                token_ids.append(tok0)

            target_offset = n_total
            pending_ctx_proj: Optional[mx.array] = None
            pending_ctx_pos = n_total
            anchor = tok0

            if use_spec:
                with mx.stream(generation_stream):
                    step_idx = 0
                    while finish_reason != "stop" and n_gen < max_tokens:
                        remaining = max_tokens - n_gen
                        V = max(1, min(self.verify_len, remaining))
                        if V == 1:
                            draft_toks: List[int] = []
                        else:
                            draft_toks = self.draft.draft_block(
                                self.model,
                                anchor_token_id=anchor,
                                new_ctx_proj=pending_ctx_proj,
                                cache=dcache,
                                ctx_start_pos=pending_ctx_pos,
                                blk_start_pos=target_offset,
                                num_draft=V - 1,
                                use_selector=True,
                                use_raw_lm_head=True,
                                short_block=True,
                            )
                            pending_ctx_proj = None

                        verify_ids = [anchor] + draft_toks
                        inp = mx.array([verify_ids], dtype=mx.int32)
                        h_v, cap_v = self.model.model(inp, cache=tcache, capture_layers=self._cap_set)
                        logits_v = self.model.apply_lm_head(h_v, return_compact=True)[0]
                        preds = _greedy_next_tokens_batch(self.model, logits_v)

                        n_match = 0
                        for j in range(V - 1):
                            if preds[j] == draft_toks[j]:
                                n_match += 1
                            else:
                                break
                        n_accept = n_match + 1

                        trim_n = V - n_accept
                        if trim_n > 0:
                            for c in tcache:
                                c.trim(trim_n)

                        fed_tokens.extend(verify_ids[:n_accept])
                        pending_ctx_proj = self.draft.project_context(
                            {k: v[:, :n_accept, :] for k, v in cap_v.items()}
                        )
                        mx.eval(pending_ctx_proj)
                        pending_ctx_pos = target_offset
                        target_offset += n_accept

                        new_toks = draft_toks[:n_match] + [preds[n_match]]
                        for nt in new_toks:
                            n_gen += 1
                            if nt in EOS_IDS:
                                finish_reason = "stop"
                                break
                            token_ids.append(nt)
                            if n_gen >= max_tokens:
                                finish_reason = "length"
                                break
                        anchor = new_toks[-1]

                        step_idx += 1
                        if step_idx % 16 == 0:
                            mx.clear_cache()

                    # Keep draft cache offset strictly equal to target cache offset for reuse.
                    if pending_ctx_proj is not None:
                        self.draft.ingest_context(pending_ctx_proj, dcache, ctx_start_pos=pending_ctx_pos)
                        mx.eval(
                            [c.keys for c in dcache if c.keys is not None],
                            [c.values for c in dcache if c.values is not None],
                        )
                new_state: Optional[Tuple[List[Any], Optional[List[Any]]]] = (tcache, dcache)
            else:
                # Non-greedy single-token path (temp > 0 or use_dflash2=False)
                with mx.stream(generation_stream):
                    cur_tok = anchor
                    step_idx = 0
                    while finish_reason != "stop" and n_gen < max_tokens:
                        h = self.model.model(mx.array([[cur_tok]], dtype=mx.int32), cache=tcache)
                        logits = self.model.apply_lm_head(h[:, -1:, :], return_compact=True)[0]
                        nt = _greedy_next_token(self.model, logits) if temp == 0.0 else _sample_next_token(self.model, logits, temp)
                        fed_tokens.append(cur_tok)
                        n_gen += 1
                        if nt in EOS_IDS:
                            finish_reason = "stop"
                            break
                        token_ids.append(nt)
                        cur_tok = nt
                        step_idx += 1
                        if step_idx % 64 == 0:
                            mx.clear_cache()
                new_state = (tcache, None) if (temp == 0.0 and self.draft is None) else None

            decode_time = time.perf_counter() - tic_dec

        gen_tps = (n_gen - 1) / decode_time if (decode_time > 0 and n_gen > 1) else 0.0
        cached_ids = ids + fed_tokens
        if new_state is not None and len(cached_ids) != self.cache_offset(new_state):
            new_state = None
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return text, cached_ids, new_state, float(gen_tps), finish_reason
