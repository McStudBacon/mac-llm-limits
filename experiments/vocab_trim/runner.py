"""Vocab / LM-head trimming runner plugin for the locked mac-llm-limits harness.

Modes:
- control:        Full 151,936 4-bit LM head with custom async greedy decode loop
                  (isolates loop overhead from LM-head trimming).
- static_prefix:  Zero-copy BPE prefix slice [0:prefix_k] + special tokens [151643:].
- two_stage_hpca: Calibrated H-PCA low-rank Stage-1 screener + exact 4-bit Stage-2 rerank.
- two_stage_hrms: Calibrated top-d channel RMS Stage-1 screener + exact 4-bit Stage-2 rerank.
"""

from __future__ import annotations

import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harness"
EXP_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from calibrate import CACHE_DIR, DEFAULT_CAL_PATH, run_calibration  # noqa: E402
from runner import BaselineRunner, TimedGenResult  # noqa: E402

SPEC_START = 151643


def _is_latin_or_common(text: str) -> bool:
    for ch in text:
        if ord(ch) < 128:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "Z", "N", "C"):
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name or "GREEK" in name:
            continue
        return False
    return True


def _build_script_keep_ids(tokenizer, vocab_size: int) -> Tuple[List[int], List[int]]:
    """Pure tokenizer-intrinsic Unicode script filter (zero eval leakage)."""
    keep_ids: List[int] = []
    drop_ids: List[int] = []
    upper = min(SPEC_START, vocab_size)
    for idx in range(upper):
        if _is_latin_or_common(tokenizer.decode([idx])):
            keep_ids.append(idx)
        else:
            drop_ids.append(idx)
    for idx in range(upper, vocab_size):
        keep_ids.append(idx)
    return keep_ids, drop_ids


class PermutedQuantizedEmbedding(nn.Module):
    """Wraps an in-place row-permuted QuantizedEmbedding for exact input lookups."""

    def __init__(self, emb: nn.Module, orig_to_row: mx.array):
        super().__init__()
        self.emb = emb
        self.orig_to_row = orig_to_row

    def __call__(self, x: mx.array) -> mx.array:
        return self.emb(self.orig_to_row[x])

    def as_linear(self, x: mx.array) -> mx.array:
        return self.emb.as_linear(x)


class VocabTrimRunner(BaselineRunner):
    """Custom LM-head runner supporting control, static_prefix, script_trim, two_stage_hpca, two_stage_hrms."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        draft_model_id: Optional[str] = None,
        mode: str = "control",
        prefix_k: int = 0,
        rank: int = 384,
        d: int = 768,
        bits: int = 4,
        group_size: int = 64,
        top_m: int = 128,
        select: str = "argpartition",
        block_size: int = 128,
        cal_path: Optional[str] = None,
        prefill_step_size: int = 2048,
    ):
        super().__init__(
            model_id=model_id,
            adapter_path=adapter_path,
            draft_model_id=draft_model_id,
        )
        self.mode = mode
        self.prefix_k = int(prefix_k)
        self.rank = int(rank)
        self.d = int(d)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.top_m = int(top_m)
        self.select = str(select)
        self.block_size = int(block_size)
        self.prefill_step_size = int(prefill_step_size)

        emb = self.model.model.embed_tokens
        self._W_q = emb.weight
        self._scales = emb.scales
        self._biases = emb.biases
        self._emb_group_size = int(emb.group_size)
        self._emb_bits = int(emb.bits)
        self._V = int(self._W_q.shape[0])
        self._H = int(self.model.args.hidden_size)
        self._n_spec = self._V - SPEC_START
        self._eos_ids = sorted({int(t) for t in (self.tokenizer.eos_token_ids or [])})

        if self.prefix_k < 0 or self.prefix_k >= SPEC_START:
            if self.prefix_k != 0:
                raise ValueError(f"prefix_k must be 0 or in (0, {SPEC_START}), got {self.prefix_k}")
        if self.mode == "static_prefix" and self.prefix_k == 0:
            raise ValueError("static_prefix mode requires prefix_k > 0")
        if self.select not in ("argpartition", "blockmax"):
            raise ValueError(f"Unsupported select={self.select!r}")

        self._V_sub = (self.prefix_k + self._n_spec) if self.prefix_k > 0 else self._V
        self._eos_compact_mask = self._build_eos_mask(self._V_sub, compact=True)
        self._eos_full_mask = self._build_eos_mask(self._V, compact=False)

        # Mode-specific tensors
        self._W_main = self._s_main = self._b_main = None
        self._W_spec = self._s_spec = self._b_spec = None
        self._W_keep = self._s_keep = self._b_keep = None
        self._row_to_orig = None
        self._orig_to_row = None
        self._eos_keep_mask = None
        self._keep_k = 0
        self._Q_r = None
        self._ch_idx = None
        self._U_q = self._U_s = self._U_b = None
        self._screener_bytes = 0

        if self.mode == "static_prefix":
            k = self.prefix_k
            self._W_main = self._W_q[:k]
            self._s_main = self._scales[:k]
            self._b_main = self._biases[:k]
            self._W_spec = self._W_q[SPEC_START:]
            self._s_spec = self._scales[SPEC_START:]
            self._b_spec = self._biases[SPEC_START:]
            self._screener_bytes = 0
        elif self.mode == "script_trim":
            keep_ids, drop_ids = _build_script_keep_ids(self.tokenizer, self._V)
            K = len(keep_ids)
            perm_np = np.array(keep_ids + drop_ids, dtype=np.int32)
            orig_to_row_np = np.empty(self._V, dtype=np.int32)
            orig_to_row_np[perm_np] = np.arange(self._V, dtype=np.int32)

            perm_arr = mx.array(perm_np, dtype=mx.int32)
            emb.weight = emb.weight[perm_arr]
            emb.scales = emb.scales[perm_arr]
            emb.biases = emb.biases[perm_arr]
            mx.eval(emb.weight, emb.scales, emb.biases)

            self._W_q = emb.weight
            self._scales = emb.scales
            self._biases = emb.biases
            self._W_keep = emb.weight[:K]
            self._s_keep = emb.scales[:K]
            self._b_keep = emb.biases[:K]
            self._keep_k = K
            self._row_to_orig = mx.array(keep_ids, dtype=mx.int32)
            self._orig_to_row = mx.array(orig_to_row_np, dtype=mx.int32)

            eos_mask_np = np.zeros(K, dtype=bool)
            for eid in self._eos_ids:
                pos = int(orig_to_row_np[eid])
                if 0 <= pos < K:
                    eos_mask_np[pos] = True
            self._eos_keep_mask = mx.array(eos_mask_np)
            self.model.model.embed_tokens = PermutedQuantizedEmbedding(emb, self._orig_to_row)
            mx.eval(self._row_to_orig, self._orig_to_row, self._eos_keep_mask)
            self._screener_bytes = 0
        elif self.mode in ("two_stage_hpca", "two_stage_hrms"):
            cpath = Path(cal_path) if cal_path else DEFAULT_CAL_PATH
            if not cpath.exists():
                run_calibration(model_id=model_id, out_path=cpath)
            cal = np.load(cpath)
            self._init_two_stage(cal)
        elif self.mode != "control":
            raise ValueError(f"Unknown mode={self.mode!r}")

        # Precompute padding needed for blockmax selector
        if self.select == "blockmax":
            B = self.block_size
            self._n_blocks = (self._V_sub + B - 1) // B
            self._pad_len = self._n_blocks * B - self._V_sub
            if self.top_m > self._n_blocks:
                raise ValueError(f"top_m={self.top_m} exceeds n_blocks={self._n_blocks}")
        else:
            self._n_blocks = 0
            self._pad_len = 0

        # Warm evaluate metadata tensors
        to_eval = [self._eos_compact_mask, self._eos_full_mask]
        if self._Q_r is not None:
            to_eval.append(self._Q_r)
        if self._ch_idx is not None:
            to_eval.append(self._ch_idx)
        if self._U_q is not None:
            to_eval.extend([self._U_q, self._U_s, self._U_b])
        mx.eval(*to_eval)

    def _build_eos_mask(self, vocab_len: int, compact: bool) -> mx.array:
        idx = mx.arange(vocab_len, dtype=mx.int32)
        mask = mx.zeros((vocab_len,), dtype=mx.bool_)
        for eid in self._eos_ids:
            if compact and self.prefix_k > 0:
                if eid < self.prefix_k:
                    pos = eid
                elif eid >= SPEC_START:
                    pos = self.prefix_k + (eid - SPEC_START)
                else:
                    continue
            else:
                pos = eid
            if 0 <= pos < vocab_len:
                mask = mask | (idx == pos)
        mx.eval(mask)
        return mask

    def _init_two_stage(self, cal) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if self.mode == "two_stage_hpca":
            dim = self.rank
            Q_np = cal["pca_Q"][:, :dim].astype(np.float32)
            self._Q_r = mx.array(Q_np).astype(mx.bfloat16)
            cache_file = (
                CACHE_DIR
                / f"screener_hpca_r{dim}_b{self.bits}_gs{self.group_size}_pk{self.prefix_k}.safetensors"
            )
            tag = f"hpca_r{dim}"
        else:
            dim = self.d
            ch_np = cal["ch_order"][:dim].astype(np.int32).copy()
            self._ch_idx = mx.array(ch_np, dtype=mx.int32)
            cache_file = (
                CACHE_DIR
                / f"screener_hrms_d{dim}_b{self.bits}_gs{self.group_size}_pk{self.prefix_k}.safetensors"
            )
            tag = f"hrms_d{dim}"

        if cache_file.exists():
            saved = mx.load(str(cache_file))
            self._U_q = saved["U_q"]
            self._U_s = saved["U_s"]
            self._U_b = saved["U_b"]
        else:
            t0 = time.perf_counter()
            print(f"[VocabTrim] Building cached screener {tag} b={self.bits} gs={self.group_size} pk={self.prefix_k}...")
            parts = []
            chunk = 16384
            # Build over kept vocabulary rows in order: [0:prefix_k] + [SPEC_START:V] (or [0:V])
            ranges = (
                [(0, self.prefix_k), (SPEC_START, self._V)]
                if self.prefix_k > 0
                else [(0, self._V)]
            )
            for lo, hi in ranges:
                for s in range(lo, hi, chunk):
                    e = min(s + chunk, hi)
                    Wc = mx.dequantize(
                        self._W_q[s:e],
                        self._scales[s:e],
                        self._biases[s:e],
                        group_size=self._emb_group_size,
                        bits=self._emb_bits,
                    )
                    if self.mode == "two_stage_hpca":
                        proj_c = Wc @ self._Q_r
                    else:
                        proj_c = Wc[:, self._ch_idx]
                    mx.eval(proj_c)
                    parts.append(proj_c)
            U = mx.concatenate(parts, axis=0)
            self._U_q, self._U_s, self._U_b = mx.quantize(
                U, group_size=self.group_size, bits=self.bits
            )
            mx.eval(self._U_q, self._U_s, self._U_b)
            mx.save_safetensors(
                str(cache_file),
                {"U_q": self._U_q, "U_s": self._U_s, "U_b": self._U_b},
            )
            print(f"[VocabTrim] Saved {cache_file.name} in {time.perf_counter() - t0:.2f}s")

        extra = int(self._U_q.nbytes + self._U_s.nbytes + self._U_b.nbytes)
        if self._Q_r is not None:
            extra += int(self._Q_r.nbytes)
        self._screener_bytes = extra

    def _map_compact_to_full(self, idx: mx.array) -> mx.array:
        if self.prefix_k > 0:
            shift = SPEC_START - self.prefix_k
            return mx.where(idx >= self.prefix_k, idx + shift, idx)
        return idx

    def _suppress_eos_full_vec(self, vec: mx.array) -> mx.array:
        return mx.where(self._eos_full_mask, mx.array(-1e9, dtype=vec.dtype), vec)

    def _suppress_eos_compact_vec(self, vec: mx.array) -> mx.array:
        return mx.where(self._eos_compact_mask, mx.array(-1e9, dtype=vec.dtype), vec)

    def _suppress_eos_selected(self, exact_sub: mx.array, top_idx: mx.array) -> mx.array:
        if not self._eos_ids:
            return exact_sub
        mask = mx.zeros(top_idx.shape, dtype=mx.bool_)
        for eid in self._eos_ids:
            mask = mask | (top_idx == eid)
        return mx.where(mask, mx.array(-1e9, dtype=exact_sub.dtype), exact_sub)

    def _select_topk_1d(self, approx: mx.array) -> mx.array:
        if self.select == "argpartition":
            return mx.argpartition(-approx, self.top_m)[: self.top_m]
        # blockmax
        if self._pad_len > 0:
            padded = mx.pad(approx, (0, self._pad_len), constant_values=-1e9)
        else:
            padded = approx
        vp = padded.reshape(self._n_blocks, self.block_size)
        local_idx = mx.argmax(vp, axis=-1)
        local_val = mx.max(vp, axis=-1)
        top_blocks = mx.argpartition(-local_val, self.top_m)[: self.top_m]
        return top_blocks * self.block_size + local_idx[top_blocks]

    def _stage1_approx(self, h: mx.array) -> mx.array:
        """h: [..., H] -> approx: [..., V_sub]."""
        if self.mode == "two_stage_hpca":
            proj = h @ self._Q_r
        else:
            proj = h[..., self._ch_idx]
        return mx.quantized_matmul(
            proj,
            self._U_q,
            self._U_s,
            self._U_b,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )

    def _lm_head_next_token(self, h: mx.array, stop_on_eos: bool) -> mx.array:
        """Given final hidden state h [1, H], return scalar token ID array."""
        if self.mode == "control":
            logits = mx.quantized_matmul(
                h,
                self._W_q,
                self._scales,
                self._biases,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )[0]
            if not stop_on_eos:
                logits = self._suppress_eos_full_vec(logits)
            return mx.argmax(logits)

        if self.mode == "script_trim":
            logits = mx.quantized_matmul(
                h,
                self._W_keep,
                self._s_keep,
                self._b_keep,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )[0]
            if not stop_on_eos:
                logits = mx.where(
                    self._eos_keep_mask,
                    mx.array(-1e9, dtype=logits.dtype),
                    logits,
                )
            return self._row_to_orig[mx.argmax(logits)]

        if self.mode == "static_prefix":
            main_l = mx.quantized_matmul(
                h,
                self._W_main,
                self._s_main,
                self._b_main,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )[0]
            spec_l = mx.quantized_matmul(
                h,
                self._W_spec,
                self._s_spec,
                self._b_spec,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )[0]
            logits = mx.concatenate([main_l, spec_l], axis=-1)
            if not stop_on_eos:
                logits = self._suppress_eos_compact_vec(logits)
            idx = mx.argmax(logits)
            return self._map_compact_to_full(idx)

        # two_stage_hpca / two_stage_hrms
        approx = self._stage1_approx(h)[0]
        if not stop_on_eos:
            approx = self._suppress_eos_compact_vec(approx)
        top_idx = self._select_topk_1d(approx)
        top_idx = self._map_compact_to_full(top_idx)
        top_idx = mx.sort(top_idx)
        exact_sub = mx.quantized_matmul(
            h,
            self._W_q[top_idx],
            self._scales[top_idx],
            self._biases[top_idx],
            transpose=True,
            group_size=self._emb_group_size,
            bits=self._emb_bits,
        )[0]
        if not stop_on_eos:
            exact_sub = self._suppress_eos_selected(exact_sub, top_idx)
        return top_idx[mx.argmax(exact_sub)]

    def _expand_compact_to_full(self, compact_logits: mx.array) -> mx.array:
        """Expand [..., prefix_k + n_spec] to [..., V] filling dropped tokens with min - 20."""
        if self.prefix_k == 0:
            return compact_logits
        k = self.prefix_k
        n_drop = SPEC_START - k
        floor_val = mx.min(compact_logits, axis=-1, keepdims=True) - mx.array(
            20.0, dtype=compact_logits.dtype
        )
        drop_shape = compact_logits.shape[:-1] + (n_drop,)
        dropped = mx.broadcast_to(floor_val, drop_shape)
        return mx.concatenate(
            [compact_logits[..., :k], dropped, compact_logits[..., k:]],
            axis=-1,
        )

    def _lm_head_full_logits(self, h_all: mx.array) -> mx.array:
        """Honest full-vocab logits [L, V] using the exact same LM head mode."""
        L = int(h_all.shape[0])
        if self.mode == "control":
            return mx.quantized_matmul(
                h_all,
                self._W_q,
                self._scales,
                self._biases,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )

        if self.mode == "script_trim":
            kept_l = mx.quantized_matmul(
                h_all,
                self._W_keep,
                self._s_keep,
                self._b_keep,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )
            n_drop = self._V - self._keep_k
            floor_val = mx.min(kept_l, axis=-1, keepdims=True) - mx.array(
                20.0, dtype=kept_l.dtype
            )
            dropped = mx.broadcast_to(floor_val, kept_l.shape[:-1] + (n_drop,))
            full_perm = mx.concatenate([kept_l, dropped], axis=-1)
            return full_perm[:, self._orig_to_row]

        if self.mode == "static_prefix":
            main_l = mx.quantized_matmul(
                h_all,
                self._W_main,
                self._s_main,
                self._b_main,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )
            spec_l = mx.quantized_matmul(
                h_all,
                self._W_spec,
                self._s_spec,
                self._b_spec,
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )
            compact = mx.concatenate([main_l, spec_l], axis=-1)
            return self._expand_compact_to_full(compact)

        # two_stage_hpca / two_stage_hrms: Stage-1 approx + scatter exact top-M
        if L == 1:
            approx = self._stage1_approx(h_all)[0]
            top_idx = self._select_topk_1d(approx)
            top_full = self._map_compact_to_full(top_idx)
            top_full = mx.sort(top_full)
            exact_sub = mx.quantized_matmul(
                h_all,
                self._W_q[top_full],
                self._scales[top_full],
                self._biases[top_full],
                transpose=True,
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            )[0]
            full_vec = self._expand_compact_to_full(approx[None])[0]
            full_vec = full_vec.at[top_full].add(exact_sub - full_vec[top_full])
            mx.eval(full_vec)
            return full_vec[None]

        # Multi-position (e.g., WikiText-2 PPL chunk L=512): chunked vectorized rerank
        out_chunks: List[mx.array] = []
        sub_c = 16
        for s in range(0, L, sub_c):
            e = min(s + sub_c, L)
            hc = h_all[s:e]  # [c, H]
            c = int(hc.shape[0])
            approx_c = self._stage1_approx(hc)  # [c, V_sub]
            if self.select == "argpartition":
                top_c = mx.argpartition(-approx_c, self.top_m, axis=-1)[:, : self.top_m]
            else:
                if self._pad_len > 0:
                    padded = mx.pad(
                        approx_c, [(0, 0), (0, self._pad_len)], constant_values=-1e9
                    )
                else:
                    padded = approx_c
                vp = padded.reshape(c, self._n_blocks, self.block_size)
                local_idx = mx.argmax(vp, axis=-1)
                local_val = mx.max(vp, axis=-1)
                top_blocks = mx.argpartition(-local_val, self.top_m, axis=-1)[:, : self.top_m]
                row_ar = mx.arange(c)[:, None]
                top_c = top_blocks * self.block_size + local_idx[row_ar, top_blocks]

            top_full_c = self._map_compact_to_full(top_c)  # [c, M]
            # Vectorized exact rerank via dequantize on gathered rows
            flat_idx = top_full_c.reshape(-1)
            W_sel = mx.dequantize(
                self._W_q[flat_idx],
                self._scales[flat_idx],
                self._biases[flat_idx],
                group_size=self._emb_group_size,
                bits=self._emb_bits,
            ).reshape(c, self.top_m, self._H)
            exact_c = mx.sum(W_sel * hc[:, None, :], axis=-1).astype(approx_c.dtype)

            full_c = self._expand_compact_to_full(approx_c)  # [c, V]
            rows = []
            for i in range(c):
                idx_i = top_full_c[i]
                rv = full_c[i]
                rv = rv.at[idx_i].add(exact_c[i] - rv[idx_i])
                rows.append(rv)
            chunk_out = mx.stack(rows, axis=0)
            mx.eval(chunk_out)
            out_chunks.append(chunk_out)

        return mx.concatenate(out_chunks, axis=0)

    def forward_logits(self, token_ids: List[int]) -> mx.array:
        x = mx.array([token_ids], dtype=mx.int32)
        h_all = self.model.model(x)[0]
        logits = self._lm_head_full_logits(h_all)
        mx.eval(logits)
        return logits

    def next_token_logits(self, token_ids: List[int]) -> mx.array:
        x = mx.array([token_ids], dtype=mx.int32)
        h_last = self.model.model(x)[0, -1:]
        logits = self._lm_head_full_logits(h_last)[0]
        mx.eval(logits)
        return logits

    def generate_timed(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        stop_on_eos: bool = True,
    ) -> TimedGenResult:
        mx.reset_peak_memory()
        prompt = mx.array(prompt_tokens, dtype=mx.int32)
        n_prompt = int(prompt.size)
        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()

        prompt_cache = make_prompt_cache(self.model)
        eos_ids = set(self._eos_ids) if stop_on_eos else set()

        text_parts: List[str] = []
        token_ids: List[int] = []
        finish_reason = "length"
        prompt_tps = 0.0
        prompt_time = 0.0

        def _decode_step(tok_arr: mx.array) -> mx.array:
            with mx.stream(generation_stream):
                h = self.model.model(tok_arr.reshape(1, 1), cache=prompt_cache)[0, -1:]
                return self._lm_head_next_token(h, stop_on_eos=stop_on_eos)

        with wired_limit(self.model, [generation_stream]):
            tic = time.perf_counter()
            with mx.stream(generation_stream):
                processed = 0
                cur = prompt
                while n_prompt - processed > 1:
                    remaining = (n_prompt - processed) - 1
                    step = min(self.prefill_step_size, remaining)
                    self.model.model(cur[:step][None], cache=prompt_cache)
                    mx.eval([c.state for c in prompt_cache])
                    processed += step
                    cur = cur[step:]
                    mx.clear_cache()

                y = _decode_step(cur)

            mx.async_eval(y)
            n = 0
            n_gen = 0
            while True:
                if n != max_tokens:
                    next_y = _decode_step(y)
                    mx.async_eval(next_y)
                if n == 0:
                    mx.eval(y)
                    prompt_time = time.perf_counter() - tic
                    prompt_tps = n_prompt / prompt_time if prompt_time > 0 else 0.0
                    tic = time.perf_counter()
                if n == max_tokens:
                    break
                tok_id = int(y.item())
                n_gen = n + 1
                if tok_id in eos_ids:
                    finish_reason = "stop"
                    break
                detokenizer.add_token(tok_id)
                token_ids.append(tok_id)
                seg = detokenizer.last_segment
                if seg:
                    text_parts.append(seg)
                if n_gen == max_tokens:
                    finish_reason = "length"
                    break
                if n % 256 == 0:
                    mx.clear_cache()
                y = next_y
                n += 1

            decode_time = time.perf_counter() - tic
            detokenizer.finalize()
            seg = detokenizer.last_segment
            if seg:
                text_parts.append(seg)

        decode_tps = n_gen / decode_time if decode_time > 0 else 0.0
        peak_memory_gb = float(mx.get_peak_memory() / 1e9)

        return TimedGenResult(
            text="".join(text_parts),
            token_ids=token_ids,
            prompt_tokens=n_prompt,
            gen_tokens=n_gen,
            prefill_tps=float(prompt_tps),
            decode_tps=float(decode_tps),
            prefill_sec=float(prompt_time),
            decode_sec=float(decode_time),
            peak_memory_gb=peak_memory_gb,
            finish_reason=finish_reason,
        )


def build_runner(
    model_id: str,
    adapter_path: Optional[str] = None,
    draft_model_id: Optional[str] = None,
    **kwargs: Any,
) -> VocabTrimRunner:
    return VocabTrimRunner(
        model_id=model_id,
        adapter_path=adapter_path,
        draft_model_id=draft_model_id,
        **kwargs,
    )
