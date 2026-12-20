"""Native MLX DFlash-2 speculative drafter for meta-models/Muse-Glimmer-1.5-30B-NVFP4.

Matches SGLang PR #59492 (`dflash.py`, `dflash_worker_v2.py`) and
`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json`:
- 5 layers, hidden_size=6656, intermediate_size=19968, 32 Q heads, 8 KV heads, head_dim=128
- Non-centered RMSNorm (eps=1e-5) for hidden_norm, norm, input/post_attn/q/k norms
- GroupedDynamicCausalConv (`attention_conv` + `mlp_conv`, taps=2, group_size=16, block_size=16)
- target_layer_ids = [1, 13, 25, 37, 49] (captured BEFORE each layer runs)
- mask_token_id = 201818, block_size = 16
- CandidateSelector (selector_rank=256, selector_top_k=16)
- Reuses target `embed_tokens` (NO embed_norm -> raw_embed) and unscaled `raw_lm_head`
"""

from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import swiglu

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from model import NVFP4Linear  # noqa: E402
from nvfp4_kernels import patch_nvfp4_fast_seq  # noqa: E402

ASSISTANT_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"


@dataclass
class DFlash2Args:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    sliding_window: int = 2048
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: Tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16

    @classmethod
    def from_config_dict(cls, cfg: dict) -> "DFlash2Args":
        dc = cfg.get("dflash_config", {})
        rp = cfg.get("rope_parameters") or {}
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(rp.get("rope_theta", 500000.0)),
            sliding_window=int(cfg.get("sliding_window", 2048)),
            block_size=int(dc.get("block_size", 16)),
            mask_token_id=int(dc.get("mask_token_id", 201818)),
            target_layer_ids=tuple(int(x) for x in dc["target_layer_ids"]),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
        )


class DFlashGroupedConv(nn.Module):
    """Grouped dynamic depthwise K-tap convolution across one DFlash-2 block."""

    def __init__(self, hidden_size: int, block_size: int, taps: int = 2, group_size: int = 16):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size
        self.base_kernel = mx.zeros((2, self.taps, self.hidden_size), dtype=mx.bfloat16)
        self.kernel_projection = nn.Linear(
            self.hidden_size, 2 * self.taps * self.num_groups, bias=False
        )

    def _convolve(self, h_2d: mx.array, delta: mx.array, side: int) -> mx.array:
        L = int(h_2d.shape[0])
        blocks = h_2d.reshape(L, self.num_groups, self.group_size)
        base = self.base_kernel[side].reshape(1, self.taps, self.num_groups, self.group_size)
        coeffs = base + delta[..., None]
        out = coeffs[:, 0] * blocks
        if self.taps > 1 and L > 1:
            pos = mx.arange(L) % self.block_size
            for tap in range(1, self.taps):
                if tap >= L:
                    break
                pad = mx.zeros((tap, self.num_groups, self.group_size), dtype=h_2d.dtype)
                shifted = mx.concatenate([pad, blocks[:-tap]], axis=0)
                mask = (pos >= tap).reshape(L, 1, 1)
                shifted = mx.where(mask, shifted, mx.zeros((), dtype=h_2d.dtype))
                out = out + coeffs[:, tap] * shifted
        return out.reshape(1, L, self.hidden_size)

    def prepare(self, h: mx.array) -> Tuple[mx.array, mx.array]:
        """h: [1, L, D] -> (pre_convolved [1, L, D], post_delta [L, taps, num_groups])."""
        L = int(h.shape[1])
        proj = self.kernel_projection(h).reshape(L, 2, self.taps, self.num_groups)
        return self._convolve(h[0], proj[:, 0], side=0), proj[:, 1]

    def finish(self, x: mx.array, post_delta: mx.array) -> mx.array:
        return self._convolve(x[0], post_delta, side=1)


class DFlashContextCache:
    """Stores ONLY accepted context K, V for one DFlash-2 layer (no block pollution)."""

    step: int = 256

    def __init__(self, max_ctx_len: int):
        self.max_ctx_len = int(max_ctx_len)
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self.slid: bool = False

    def trim(self, n: int) -> int:
        if self.slid or n < 0 or n > self.offset:
            return -1
        self.offset -= int(n)
        return int(n)

    def clone(self) -> "DFlashContextCache":
        c = DFlashContextCache(self.max_ctx_len)
        c.offset = int(self.offset)
        c.slid = bool(self.slid)
        c.keys = mx.array(self.keys) if self.keys is not None else None
        c.values = mx.array(self.values) if self.values is not None else None
        return c

    def append_and_window(
        self, k_new: Optional[mx.array], v_new: Optional[mx.array]
    ) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        if k_new is not None and v_new is not None and int(k_new.shape[2]) > 0:
            n_new = int(k_new.shape[2])
            B, H, _, D = k_new.shape
            if self.keys is None:
                alloc = max(self.step, n_new)
                self.keys = mx.zeros((B, H, alloc, D), dtype=k_new.dtype)
                self.values = mx.zeros((B, H, alloc, D), dtype=v_new.dtype)
            elif self.offset + n_new > int(self.keys.shape[2]):
                cur_len = int(self.keys.shape[2])
                if cur_len > self.max_ctx_len:
                    # Slide buffer to keep only the most recent max_ctx_len context tokens.
                    self.slid = True
                    keep_k = self.keys[:, :, self.offset - self.max_ctx_len : self.offset, :]
                    keep_v = self.values[:, :, self.offset - self.max_ctx_len : self.offset, :]
                    self.keys = mx.concatenate([keep_k, k_new], axis=2)
                    self.values = mx.concatenate([keep_v, v_new], axis=2)
                    self.offset = int(self.keys.shape[2])
                    return self.keys[:, :, -self.max_ctx_len :, :], self.values[:, :, -self.max_ctx_len :, :]
                grow = max(self.step, n_new)
                pad_k = mx.zeros((B, H, grow, D), dtype=k_new.dtype)
                pad_v = mx.zeros((B, H, grow, D), dtype=v_new.dtype)
                self.keys = mx.concatenate([self.keys, pad_k], axis=2)
                self.values = mx.concatenate([self.values, pad_v], axis=2)
            # Normal fast in-place slice assign (check if we already slid past buffer cap)
            if self.offset >= int(self.keys.shape[2]):
                self.slid = True
                keep_start = max(0, int(self.keys.shape[2]) - self.max_ctx_len + n_new)
                self.keys = mx.concatenate([self.keys[:, :, keep_start:, :], k_new], axis=2)
                self.values = mx.concatenate([self.values[:, :, keep_start:, :], v_new], axis=2)
                self.offset += n_new
            else:
                self.keys[:, :, self.offset : self.offset + n_new, :] = k_new
                self.values[:, :, self.offset : self.offset + n_new, :] = v_new
                self.offset += n_new

        if self.keys is None or self.offset == 0:
            return None, None
        valid = min(self.offset, int(self.keys.shape[2]))
        if valid <= self.max_ctx_len:
            return self.keys[:, :, :valid, :], self.values[:, :, :valid, :]
        return self.keys[:, :, valid - self.max_ctx_len : valid, :], self.values[:, :, valid - self.max_ctx_len : valid, :]


def clone_draft_cache(caches: List[DFlashContextCache]) -> List[DFlashContextCache]:
    return [c.clone() for c in caches]


class DFlash2Attention(nn.Module):
    def __init__(self, args: DFlash2Args):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        self.q_proj: Optional[NVFP4Linear] = NVFP4Linear(self.q_dim, args.hidden_size)
        self.k_proj: Optional[NVFP4Linear] = NVFP4Linear(self.kv_dim, args.hidden_size)
        self.v_proj: Optional[NVFP4Linear] = NVFP4Linear(self.kv_dim, args.hidden_size)
        self.qkv_proj: Optional[NVFP4Linear] = None
        self.kv_proj: Optional[NVFP4Linear] = None
        self.o_proj = NVFP4Linear(args.hidden_size, self.q_dim)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=args.rope_theta)

    def try_fuse_kv(self) -> bool:
        """Fuse k_proj + v_proj when weight_scale_2 matches (used for context updates)."""
        if self.kv_proj is not None:
            return True
        if self.k_proj is None or self.v_proj is None:
            return False
        if float(self.k_proj.weight_scale_2.item()) != float(self.v_proj.weight_scale_2.item()):
            return False
        fused = NVFP4Linear(self.kv_dim * 2, self.k_proj.in_features)
        fused.weight = mx.concatenate([self.k_proj.weight, self.v_proj.weight], axis=0)
        fused.scales = mx.concatenate([self.k_proj.scales, self.v_proj.scales], axis=0)
        fused.weight_scale_2 = self.k_proj.weight_scale_2
        mx.eval(fused.weight, fused.scales, fused.weight_scale_2)
        self.kv_proj = fused
        return True

    def try_fuse_qkv(self) -> bool:
        if self.qkv_proj is not None:
            return True
        sk = float(self.k_proj.weight_scale_2.item())
        sv = float(self.v_proj.weight_scale_2.item())
        sq = float(self.q_proj.weight_scale_2.item())
        if not (sq == sk == sv):
            return False
        fused = NVFP4Linear(self.q_dim + 2 * self.kv_dim, self.q_proj.in_features)
        fused.weight = mx.concatenate([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], axis=0)
        fused.scales = mx.concatenate([self.q_proj.scales, self.k_proj.scales, self.v_proj.scales], axis=0)
        fused.weight_scale_2 = self.q_proj.weight_scale_2
        mx.eval(fused.weight, fused.scales, fused.weight_scale_2)
        self.qkv_proj = fused
        return True

    def __call__(
        self,
        h_blk: mx.array,
        new_ctx_proj: Optional[mx.array],
        ctx_cache: DFlashContextCache,
        ctx_start_pos: int,
        blk_start_pos: int,
    ) -> mx.array:
        B, L_blk, _ = h_blk.shape

        k_ctx = None
        v_ctx = None
        if new_ctx_proj is not None and int(new_ctx_proj.shape[1]) > 0:
            L_ctx = int(new_ctx_proj.shape[1])
            if self.kv_proj is not None:
                kv_c = self.kv_proj(new_ctx_proj)
                k_ctx, v_ctx = mx.split(kv_c, [self.kv_dim], axis=-1)
            else:
                k_ctx = self.k_proj(new_ctx_proj)
                v_ctx = self.v_proj(new_ctx_proj)
            k_ctx = k_ctx.reshape(B, L_ctx, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v_ctx = v_ctx.reshape(B, L_ctx, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            k_ctx = self.rope(self.k_norm(k_ctx), offset=ctx_start_pos)

        k_past, v_past = ctx_cache.append_and_window(k_ctx, v_ctx)

        if self.qkv_proj is not None:
            qkv = self.qkv_proj(h_blk)
            q_blk, k_blk, v_blk = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        else:
            q_blk = self.q_proj(h_blk)
            k_blk = self.k_proj(h_blk)
            v_blk = self.v_proj(h_blk)

        q_blk = q_blk.reshape(B, L_blk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_blk = k_blk.reshape(B, L_blk, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v_blk = v_blk.reshape(B, L_blk, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q_blk = self.rope(self.q_norm(q_blk), offset=blk_start_pos)
        k_blk = self.rope(self.k_norm(k_blk), offset=blk_start_pos)

        if k_past is not None:
            k_all = mx.concatenate([k_past, k_blk], axis=2)
            v_all = mx.concatenate([v_past, v_blk], axis=2)
        else:
            k_all, v_all = k_blk, v_blk

        # Bidirectional within block + attends to sliding-window context K/V.
        out = mx.fast.scaled_dot_product_attention(q_blk, k_all, v_all, scale=self.scale, mask=None)
        out = out.transpose(0, 2, 1, 3).reshape(B, L_blk, self.q_dim)
        return self.o_proj(out)

    def ingest_context_only(
        self,
        new_ctx_proj: mx.array,
        ctx_cache: DFlashContextCache,
        ctx_start_pos: int,
    ) -> None:
        """Populate context KV cache during prefill without running block queries."""
        B, L_ctx, _ = new_ctx_proj.shape
        if L_ctx == 0:
            return
        if self.kv_proj is not None:
            kv_c = self.kv_proj(new_ctx_proj)
            k_ctx, v_ctx = mx.split(kv_c, [self.kv_dim], axis=-1)
        else:
            k_ctx = self.k_proj(new_ctx_proj)
            v_ctx = self.v_proj(new_ctx_proj)
        k_ctx = k_ctx.reshape(B, L_ctx, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v_ctx = v_ctx.reshape(B, L_ctx, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_ctx = self.rope(self.k_norm(k_ctx), offset=ctx_start_pos)
        ctx_cache.append_and_window(k_ctx, v_ctx)


class DFlash2MLP(nn.Module):
    def __init__(self, args: DFlash2Args):
        super().__init__()
        self.intermediate_size = args.intermediate_size
        self.gate_proj: Optional[NVFP4Linear] = NVFP4Linear(args.intermediate_size, args.hidden_size)
        self.up_proj: Optional[NVFP4Linear] = NVFP4Linear(args.intermediate_size, args.hidden_size)
        self.gate_up_proj: Optional[NVFP4Linear] = None
        self.down_proj = NVFP4Linear(args.hidden_size, args.intermediate_size)

    def try_fuse_gate_up(self) -> bool:
        if self.gate_up_proj is not None:
            return True
        if float(self.gate_proj.weight_scale_2.item()) != float(self.up_proj.weight_scale_2.item()):
            return False
        fused = NVFP4Linear(self.intermediate_size * 2, self.gate_proj.in_features)
        fused.weight = mx.concatenate([self.gate_proj.weight, self.up_proj.weight], axis=0)
        fused.scales = mx.concatenate([self.gate_proj.scales, self.up_proj.scales], axis=0)
        fused.weight_scale_2 = self.gate_proj.weight_scale_2
        mx.eval(fused.weight, fused.scales, fused.weight_scale_2)
        self.gate_up_proj = fused
        self.gate_proj = None
        self.up_proj = None
        return True

    def __call__(self, x: mx.array) -> mx.array:
        if self.gate_up_proj is not None:
            gu = self.gate_up_proj(x)
            gate, up = mx.split(gu, [self.intermediate_size], axis=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        return self.down_proj(swiglu(gate, up))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, args: DFlash2Args):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_conv = DFlashGroupedConv(
            args.hidden_size, args.block_size, args.conv_kernel_size, args.conv_group_size
        )
        self.self_attn = DFlash2Attention(args)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp_conv = DFlashGroupedConv(
            args.hidden_size, args.block_size, args.conv_kernel_size, args.conv_group_size
        )
        self.mlp = DFlash2MLP(args)

    def __call__(
        self,
        h_blk: mx.array,
        new_ctx_proj: Optional[mx.array],
        ctx_cache: DFlashContextCache,
        ctx_start_pos: int,
        blk_start_pos: int,
    ) -> mx.array:
        res = h_blk
        x, attn_ker = self.attention_conv.prepare(self.input_layernorm(h_blk))
        x = self.self_attn(x, new_ctx_proj, ctx_cache, ctx_start_pos, blk_start_pos)
        x = self.attention_conv.finish(x, attn_ker)
        h = res + x

        res = h
        x, mlp_ker = self.mlp_conv.prepare(self.post_attention_layernorm(h))
        x = self.mlp(x)
        x = self.mlp_conv.finish(x, mlp_ker)
        return res + x


class CandidateSelector(nn.Module):
    """DFlash-2 low-rank predecessor-conditioned bilinear candidate path selector."""

    def __init__(self, vocab_size: int, hidden_size: int, state_rank: int, top_k: int):
        super().__init__()
        self.top_k = int(top_k)
        self.state_rank = int(state_rank)
        self.hidden_projection = nn.Linear(hidden_size, self.state_rank, bias=False)
        self.predecessor_codebook = mx.zeros((vocab_size, self.state_rank), dtype=mx.bfloat16)
        self.successor_codebook = mx.zeros((vocab_size, self.state_rank), dtype=mx.bfloat16)

    def select_greedy(
        self,
        pred_hidden: mx.array,
        candidate_ids: mx.array,
        unary_logits: mx.array,
        anchor_token_id: int,
    ) -> List[int]:
        """pred_hidden: [S, H], candidate_ids: [S, K], unary_logits: [S, K] -> S token IDs."""
        g = self.hidden_projection(pred_hidden).astype(mx.float32)  # [S, R]
        # Gather all successor vectors in one op: [S, K, R]
        succ = self.successor_codebook[candidate_ids].astype(mx.float32)
        mx.eval(g, succ, candidate_ids, unary_logits)
        g_np = np.asarray(g)
        cids_np = np.asarray(candidate_ids)
        u_np = np.asarray(unary_logits)
        succ_np = np.asarray(succ)

        S = int(cids_np.shape[0])
        chosen: List[int] = []
        prev_tok = int(anchor_token_id)
        for e in range(S):
            p_vec = np.asarray(self.predecessor_codebook[prev_tok].astype(mx.float32))
            query = p_vec * g_np[e]  # [R]
            scores = u_np[e] + (succ_np[e] @ query)  # [K]
            best_c = int(np.argmax(scores))
            prev_tok = int(cids_np[e, best_c])
            chosen.append(prev_tok)
        return chosen


class DFlash2DraftModel(nn.Module):
    def __init__(self, args: DFlash2Args):
        super().__init__()
        self.args = args
        self.fc = NVFP4Linear(args.hidden_size, len(args.target_layer_ids) * args.hidden_size)
        self.hidden_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [DFlash2DecoderLayer(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            args.vocab_size, args.hidden_size, args.selector_rank, args.selector_top_k
        )

    def make_cache(self) -> List[DFlashContextCache]:
        max_ctx = max(1, self.args.sliding_window - self.args.block_size)
        return [DFlashContextCache(max_ctx) for _ in range(self.args.num_hidden_layers)]

    def project_context(self, captured: Dict[int, mx.array]) -> mx.array:
        """Concatenate target captures in exact `target_layer_ids` order and project."""
        feats = [captured[i] for i in self.args.target_layer_ids]
        cat = mx.concatenate(feats, axis=-1)
        return self.hidden_norm(self.fc(cat))

    def ingest_context(
        self,
        new_ctx_proj: mx.array,
        cache: List[DFlashContextCache],
        ctx_start_pos: int,
    ) -> None:
        """Fast prefill path: populate draft K/V cache without running block denoising."""
        for layer, c in zip(self.layers, cache):
            layer.self_attn.ingest_context_only(new_ctx_proj, c, ctx_start_pos)

    def forward_block(
        self,
        noise_embeds: mx.array,
        new_ctx_proj: Optional[mx.array],
        cache: List[DFlashContextCache],
        ctx_start_pos: int,
        blk_start_pos: int,
    ) -> mx.array:
        h = noise_embeds
        for layer, c in zip(self.layers, cache):
            h = layer(h, new_ctx_proj, c, ctx_start_pos, blk_start_pos)
        return self.norm(h)

    def draft_block(
        self,
        target_model,
        anchor_token_id: int,
        new_ctx_proj: Optional[mx.array],
        cache: List[DFlashContextCache],
        ctx_start_pos: int,
        blk_start_pos: int,
        num_draft: Optional[int] = None,
        use_selector: bool = True,
        use_raw_lm_head: bool = True,
        short_block: bool = True,
    ) -> List[int]:
        """Draft `block_size - 1` (or `num_draft`) tokens in ONE parallel forward pass.

        When `short_block=True` and `num_draft` is given, runs only `num_draft + 1` tokens
        through the 5-layer drafter (hitting the fast small-M Metal kernel: ~25 ms vs ~60 ms).
        """
        n_pred = (self.args.block_size - 1) if num_draft is None else min(self.args.block_size - 1, int(num_draft))
        B = (n_pred + 1) if (short_block and n_pred < self.args.block_size - 1) else self.args.block_size
        block_ids = [int(anchor_token_id)] + [self.args.mask_token_id] * (B - 1)
        noise_embeds = target_model.model.embed_tokens.raw_embed(
            mx.array([block_ids], dtype=mx.int32)
        )
        draft_h = self.forward_block(noise_embeds, new_ctx_proj, cache, ctx_start_pos, blk_start_pos)
        pred_hidden = draft_h[0, 1 : 1 + n_pred, :]  # [n_pred, H]

        if use_raw_lm_head:
            logits = target_model.raw_lm_head(pred_hidden[None], return_compact=True)[0]
        else:
            logits = target_model.apply_lm_head(pred_hidden[None], return_compact=True)[0]

        K = self.args.selector_top_k
        if not use_selector:
            idx = mx.argmax(logits, axis=-1)
            if target_model.lm_head_keep_ids is not None:
                tok_ids = target_model.lm_head_keep_ids[idx]
            else:
                tok_ids = idx
            mx.eval(tok_ids)
            return [int(x) for x in tok_ids.tolist()]

        # Top-K candidates via argpartition (descending).
        part_idx = mx.argpartition(-logits, K, axis=-1)[:, :K]
        part_vals = mx.take_along_axis(logits, part_idx, axis=-1)
        order = mx.argsort(-part_vals, axis=-1)
        top_local = mx.take_along_axis(part_idx, order, axis=-1)
        top_vals = mx.take_along_axis(part_vals, order, axis=-1)
        if target_model.lm_head_keep_ids is not None:
            cand_ids = target_model.lm_head_keep_ids[top_local]
        else:
            cand_ids = top_local

        return self.candidate_selector.select_greedy(
            pred_hidden, cand_ids, top_vals, anchor_token_id=anchor_token_id
        )


def _resolve_draft_module(model: DFlash2DraftModel, prefix: str):
    if prefix == "fc":
        return model.fc
    if prefix == "hidden_norm":
        return model.hidden_norm
    if prefix == "norm":
        return model.norm
    if prefix.startswith("candidate_selector."):
        sub = prefix.split(".")[1:]
        mod = model.candidate_selector
        for s in sub:
            mod = getattr(mod, s)
        return mod
    if prefix.startswith("layers."):
        parts = prefix.split(".")
        idx = int(parts[1])
        mod = model.layers[idx]
        for s in parts[2:]:
            mod = getattr(mod, s)
        return mod
    return None


def load_dflash2_nvfp4(
    assistant_dir: str | Path,
    fuse_projections: bool = True,
    fast_seq_lens: Optional[Iterable[int]] = None,
    verbose: bool = True,
) -> DFlash2DraftModel:
    assistant_dir = Path(assistant_dir)
    cfg = json.loads((assistant_dir / "config.json").read_text(encoding="utf-8"))
    args = DFlash2Args.from_config_dict(cfg)
    draft = DFlash2DraftModel(args)

    raw = mx.load(str(assistant_dir / "model.safetensors"))
    if verbose:
        print(f"Loading DFlash-2 assistant from {assistant_dir.name} ({len(raw)} tensors)")

    pending_triplets: Dict[str, Dict[str, mx.array]] = {}
    loaded_nvfp4 = 0
    loaded_plain = 0

    for key, tensor in raw.items():
        if key.endswith(".weight_scale_2"):
            prefix, slot = key[: -len(".weight_scale_2")], "scale2"
        elif key.endswith(".weight_scale"):
            prefix, slot = key[: -len(".weight_scale")], "scale"
        elif key.endswith(".weight"):
            prefix, slot = key[: -len(".weight")], "weight"
        else:
            # Direct parameters: base_kernel, predecessor_codebook, successor_codebook
            parts = key.split(".")
            obj = draft
            for p in parts[:-1]:
                obj = obj[int(p)] if isinstance(obj, list) else getattr(obj, p)
            setattr(obj, parts[-1], tensor.astype(mx.bfloat16))
            loaded_plain += 1
            continue

        mod = _resolve_draft_module(draft, prefix)
        if mod is None:
            raise KeyError(f"Unmapped DFlash-2 tensor: {key} (prefix={prefix})")

        if isinstance(mod, NVFP4Linear):
            bucket = pending_triplets.setdefault(prefix, {})
            bucket[slot] = tensor
            if len(bucket) == 3:
                mod.set_nvfp4(bucket["weight"], bucket["scale"], bucket["scale2"])
                mx.eval(mod.weight, mod.scales, mod.weight_scale_2)
                del pending_triplets[prefix]
                loaded_nvfp4 += 1
        else:
            mod.weight = tensor.astype(mx.bfloat16)
            mx.eval(mod.weight)
            loaded_plain += 1

    del raw
    gc.collect()
    mx.clear_cache()

    if pending_triplets:
        raise RuntimeError(f"Incomplete DFlash-2 NVFP4 triplets: {list(pending_triplets.keys())}")

    expected_nvfp4 = 1 + args.num_hidden_layers * 7  # fc + 5 * (q,k,v,o,gate,up,down)
    if verbose:
        print(
            f"DFlash-2 weight check: nvfp4={loaded_nvfp4}/{expected_nvfp4}, "
            f"plain={loaded_plain}, block_size={args.block_size}, "
            f"target_layer_ids={list(args.target_layer_ids)}, "
            f"selector=({args.selector_rank}, top{args.selector_top_k})"
        )
        print(
            f"DFlash-2 norm means: hidden_norm={float(mx.mean(draft.hidden_norm.weight.astype(mx.float32)).item()):.3f}, "
            f"norm={float(mx.mean(draft.norm.weight.astype(mx.float32)).item()):.3f}, "
            f"l0.q_norm={float(mx.mean(draft.layers[0].self_attn.q_norm.weight.astype(mx.float32)).item()):.3f}"
        )

    if loaded_nvfp4 != expected_nvfp4:
        raise RuntimeError(f"DFlash-2 NVFP4 count mismatch: {loaded_nvfp4} vs {expected_nvfp4}")

    if fuse_projections:
        f_kv = f_qkv = f_gu = 0
        for layer in draft.layers:
            if layer.self_attn.try_fuse_kv():
                f_kv += 1
            if layer.self_attn.try_fuse_qkv():
                f_qkv += 1
            if layer.mlp.try_fuse_gate_up():
                f_gu += 1
        mx.clear_cache()
        if verbose:
            print(f"DFlash-2 fused: kv={f_kv}/5, qkv={f_qkv}/5, gate_up={f_gu}/5")

    if fast_seq_lens:
        n_p = patch_nvfp4_fast_seq(draft, seq_lens=fast_seq_lens)
        if verbose:
            print(f"DFlash-2 patched {n_p} NVFP4Linears with custom Metal kernel")

    if verbose:
        from mlx.utils import tree_flatten

        total_bytes = sum(v.nbytes for _, v in tree_flatten(draft.parameters()))
        print(f"DFlash-2 loaded param bytes: {total_bytes / 1e9:.3f} GB ({total_bytes / 1024**3:.3f} GiB)")

    return draft
