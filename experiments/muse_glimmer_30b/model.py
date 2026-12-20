"""Native MLX NVFP4 inference engine for meta-models/Muse-Glimmer-1.5-30B-NVFP4.

Matches transformers/models/muse_glimmer/modeling_muse_glimmer.py exact math:
- Centered RMSNorm (1.0 + weight) for input/post_attn/pre_ff/post_ff norms
  (eps=1e-5 for input/pre_ff, eps=1e-8 for post_attn/post_ff)
- Standard NON-centered RMSNorm for final model.norm (eps=1e-5)
- Weight-less RMSNorm on embed_tokens output and qk_norm (q *= qk_scale_factor)
- Hybrid attention: 39 sliding_window=2048 RoPE layers + 13 full-attention NoPE layers
- Attention output gate: attn_out = attn_out * sigmoid(gate_proj(x))
- Untied NVFP4 lm_head with output_multiplier and tanh softcap (T=20.0)
- Zero-copy ModelOpt NVFP4 (uint8 E2M1 -> uint32, F8_E4M3 -> uint8, weight_scale_2 fp32)
"""

from __future__ import annotations

import gc
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    create_attention_mask,
    create_causal_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache, RotatingKVCache


class SlidingKVCache(KVCache):
    """Exact trimmable sliding-window KV cache (avoids RotatingKVCache concat/trim limits)."""

    def __init__(self, max_size: int):
        super().__init__()
        self.window_size = int(max_size)

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        w = window_size if window_size is not None else self.window_size
        if self.offset + N > w:
            return create_causal_mask(N, offset=self.offset, window_size=w)
        if return_array:
            return create_causal_mask(N, offset=self.offset, window_size=w)
        return "causal" if N > 1 else None

    def clone(self) -> "SlidingKVCache":
        c = SlidingKVCache(self.window_size)
        c.offset = int(self.offset)
        c.keys = mx.array(self.keys) if self.keys is not None else None
        c.values = mx.array(self.values) if self.values is not None else None
        return c


def clone_target_cache(caches: List[KVCache]) -> List[KVCache]:
    out: List[KVCache] = []
    for c in caches:
        if isinstance(c, SlidingKVCache):
            out.append(c.clone())
        else:
            nc = KVCache()
            nc.offset = int(c.offset)
            nc.keys = mx.array(c.keys) if c.keys is not None else None
            nc.values = mx.array(c.values) if c.values is not None else None
            out.append(nc)
    return out


@dataclass
class MuseGlimmerTextArgs:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    sliding_window: int = 2048
    rope_theta: float = 500000.0
    layer_types: Tuple[str, ...] = ()
    layer_rope_theta: Tuple[float, ...] = ()
    bos_token_id: int = 200000
    eos_token_id: int = 200001
    pad_token_id: int = 200018

    @classmethod
    def from_config_dict(cls, cfg: dict) -> "MuseGlimmerTextArgs":
        tc = cfg.get("text_config", cfg)
        rp = tc.get("rope_parameters") or {}
        return cls(
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", tc["hidden_size"] // tc["num_attention_heads"])),
            vocab_size=int(tc["vocab_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            post_norm_eps=float(tc.get("post_norm_eps", 1e-8)),
            qk_scale_factor=float(tc.get("qk_scale_factor", 1.0)),
            output_multiplier=float(tc.get("output_multiplier", 1.0)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 0.0)),
            sliding_window=int(tc.get("sliding_window", 2048)),
            rope_theta=float(rp.get("rope_theta", 500000.0)),
            layer_types=tuple(tc["layer_types"]),
            layer_rope_theta=tuple(float(x) for x in tc["layer_rope_theta"]),
            bos_token_id=int(tc.get("bos_token_id", 200000)),
            eos_token_id=int(tc.get("eos_token_id", 200001)),
            pad_token_id=int(tc.get("pad_token_id", 200018)),
        )


def _as_scalar_f32(arr: mx.array) -> mx.array:
    return arr.reshape(()).astype(mx.float32)


class NVFP4Linear(nn.Module):
    """ModelOpt NVFP4 linear executed via MLX native `quantized_matmul(..., mode='nvfp4')`."""

    def __init__(self, out_features: int, in_features: int):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.weight = mx.zeros((out_features, in_features // 8), dtype=mx.uint32)
        self.scales = mx.zeros((out_features, in_features // 16), dtype=mx.uint8)
        self.weight_scale_2 = mx.ones((), dtype=mx.float32)

    def set_nvfp4(self, w_u8: mx.array, sc_u8: mx.array, scale2: mx.array) -> None:
        self.weight = w_u8.view(mx.uint32) if w_u8.dtype == mx.uint8 else w_u8
        self.scales = sc_u8
        self.weight_scale_2 = _as_scalar_f32(scale2)

    def __call__(self, x: mx.array) -> mx.array:
        # Exact float32 pre-scaling on the smaller dim (K), avoiding a separate pass over N.
        x_s = (x.astype(mx.float32) * self.weight_scale_2).astype(x.dtype)
        return mx.quantized_matmul(
            x_s,
            self.weight,
            self.scales,
            transpose=True,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

    def post_scale_forward(self, x: mx.array) -> mx.array:
        y = mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            transpose=True,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )
        return (y.astype(mx.float32) * self.weight_scale_2).astype(x.dtype)


class NVFP4NormedEmbedding(nn.Module):
    """NVFP4 embedding lookup followed by weight-less RMSNorm (exposes raw_embed for DFlash-2)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, eps: float = 1e-5):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = mx.zeros((num_embeddings, embedding_dim // 8), dtype=mx.uint32)
        self.scales = mx.zeros((num_embeddings, embedding_dim // 16), dtype=mx.uint8)
        self.weight_scale_2 = mx.ones((), dtype=mx.float32)

    def set_nvfp4(self, w_u8: mx.array, sc_u8: mx.array, scale2: mx.array) -> None:
        self.weight = w_u8.view(mx.uint32) if w_u8.dtype == mx.uint8 else w_u8
        self.scales = sc_u8
        self.weight_scale_2 = _as_scalar_f32(scale2)

    def raw_embed(self, ids: mx.array) -> mx.array:
        flat = ids.reshape(-1)
        w = mx.dequantize(
            self.weight[flat],
            self.scales[flat],
            group_size=16,
            bits=4,
            mode="nvfp4",
            dtype=mx.bfloat16,
        )
        w = (w.astype(mx.float32) * self.weight_scale_2).astype(mx.bfloat16)
        return w.reshape(ids.shape + (self.embedding_dim,))

    def __call__(self, ids: mx.array) -> mx.array:
        return mx.fast.rms_norm(self.raw_embed(ids), None, eps=self.eps)


class CenteredRMSNorm(nn.Module):
    """RMSNorm using effective weight (1.0 + weight), precomputed at load time."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)

    def set_raw_weight(self, w: mx.array) -> None:
        self.weight = (1.0 + w.astype(mx.float32)).astype(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, eps=self.eps)


class MuseGlimmerAttention(nn.Module):
    def __init__(self, args: MuseGlimmerTextArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.rms_norm_eps = args.rms_norm_eps
        self.qk_scale_factor = args.qk_scale_factor

        self.q_proj: Optional[NVFP4Linear] = NVFP4Linear(self.q_dim, args.hidden_size)
        self.k_proj: Optional[NVFP4Linear] = NVFP4Linear(self.kv_dim, args.hidden_size)
        self.v_proj: Optional[NVFP4Linear] = NVFP4Linear(self.kv_dim, args.hidden_size)
        self.gate_proj: Optional[NVFP4Linear] = NVFP4Linear(self.q_dim, args.hidden_size)
        self.qkvg_proj: Optional[NVFP4Linear] = None
        self.o_proj = NVFP4Linear(args.hidden_size, self.q_dim)

        rope_theta = args.layer_rope_theta[layer_idx] if args.layer_rope_theta else args.rope_theta
        self.use_rope = rope_theta > 0.0
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta) if self.use_rope else None

    def try_fuse_qkvg(self) -> bool:
        if self.qkvg_proj is not None:
            return True
        s_q = float(self.q_proj.weight_scale_2.item())
        s_k = float(self.k_proj.weight_scale_2.item())
        s_v = float(self.v_proj.weight_scale_2.item())
        s_g = float(self.gate_proj.weight_scale_2.item())
        if not (s_q == s_k == s_v == s_g):
            return False
        fused = NVFP4Linear(self.q_dim * 2 + self.kv_dim * 2, self.q_proj.in_features)
        fused.weight = mx.concatenate(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.gate_proj.weight],
            axis=0,
        )
        fused.scales = mx.concatenate(
            [self.q_proj.scales, self.k_proj.scales, self.v_proj.scales, self.gate_proj.scales],
            axis=0,
        )
        fused.weight_scale_2 = self.q_proj.weight_scale_2
        mx.eval(fused.weight, fused.scales, fused.weight_scale_2)
        self.qkvg_proj = fused
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        self.gate_proj = None
        return True

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache=None,
    ) -> mx.array:
        B, L, _ = x.shape

        if self.qkvg_proj is not None:
            qkvg = self.qkvg_proj(x)
            s1 = self.q_dim
            s2 = s1 + self.kv_dim
            s3 = s2 + self.kv_dim
            q, k, v, gate = mx.split(qkvg, [s1, s2, s3], axis=-1)
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            gate = self.gate_proj(x)

        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rms_norm(q, None, eps=self.rms_norm_eps) * self.qk_scale_factor
        k = mx.fast.rms_norm(k, None, eps=self.rms_norm_eps)

        if cache is not None:
            if self.rope is not None:
                q = self.rope(q, offset=cache.offset)
                k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        elif self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = out * mx.sigmoid(gate)
        return self.o_proj(out)


class MuseGlimmerMLP(nn.Module):
    def __init__(self, args: MuseGlimmerTextArgs):
        super().__init__()
        self.intermediate_size = args.intermediate_size
        self.gate_proj: Optional[NVFP4Linear] = NVFP4Linear(args.intermediate_size, args.hidden_size)
        self.up_proj: Optional[NVFP4Linear] = NVFP4Linear(args.intermediate_size, args.hidden_size)
        self.gate_up_proj: Optional[NVFP4Linear] = None
        self.down_proj = NVFP4Linear(args.hidden_size, args.intermediate_size)

    def try_fuse_gate_up(self) -> bool:
        if self.gate_up_proj is not None:
            return True
        s_g = float(self.gate_proj.weight_scale_2.item())
        s_u = float(self.up_proj.weight_scale_2.item())
        if s_g != s_u:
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


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, args: MuseGlimmerTextArgs, layer_idx: int):
        super().__init__()
        self.self_attn = MuseGlimmerAttention(args, layer_idx)
        self.mlp = MuseGlimmerMLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.post_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache=None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = x + self.post_attention_layernorm(r)
        r = self.mlp(self.pre_feedforward_layernorm(h))
        return h + self.post_feedforward_layernorm(r)


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, args: MuseGlimmerTextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = NVFP4NormedEmbedding(
            args.vocab_size, args.hidden_size, eps=args.rms_norm_eps
        )
        self.layers = [
            MuseGlimmerDecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        # Final norm is standard NON-centered RMSNorm!
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self._global_layer_idx = next(
            (i for i, t in enumerate(args.layer_types) if t == "full_attention"),
            3,
        )
        self._sliding_layer_idx = next(
            (i for i, t in enumerate(args.layer_types) if t == "sliding_attention"),
            0,
        )

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Set[int]] = None,
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)

        if cache is None:
            cache = [None] * len(self.layers)

        global_mask = create_attention_mask(h, cache[self._global_layer_idx])
        sliding_mask = create_attention_mask(
            h, cache[self._sliding_layer_idx], window_size=self.args.sliding_window
        )

        captured: Dict[int, mx.array] = {}
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            # Capture BEFORE layer runs, matching SGLang muse_glimmer.py (L425-428).
            if capture_layers is not None and i in capture_layers:
                captured[i] = h
            mask = global_mask if self.args.layer_types[i] == "full_attention" else sliding_mask
            h = layer(h, mask=mask, cache=c)

        h = self.norm(h)
        if capture_layers is not None:
            return h, captured
        return h


class MuseGlimmerTextForCausalLM(nn.Module):
    def __init__(self, args: MuseGlimmerTextArgs):
        super().__init__()
        self.args = args
        self.model = MuseGlimmerTextModel(args)
        self.lm_head = NVFP4Linear(args.vocab_size, args.hidden_size)
        self.lm_head_keep_ids: Optional[mx.array] = None  # set if trim_lm_head=True
        self._softcap = args.final_logit_softcapping
        self._out_scale = (
            args.output_multiplier / args.final_logit_softcapping
            if args.final_logit_softcapping > 0
            else args.output_multiplier
        )

    def make_cache(self, trimmable: bool = False):
        caches = []
        for ltype in self.args.layer_types:
            if ltype == "full_attention":
                caches.append(KVCache())
            elif trimmable:
                caches.append(SlidingKVCache(self.args.sliding_window))
            else:
                caches.append(RotatingKVCache(max_size=self.args.sliding_window))
        return caches

    def raw_lm_head(self, h: mx.array, return_compact: bool = False) -> mx.array:
        """Unscaled, un-softcapped LM-head logits (matches SGLang DFlash2DraftModel)."""
        logits = self.lm_head(h).astype(mx.float32)
        if self.lm_head_keep_ids is not None and not return_compact:
            V = self.args.vocab_size
            full = mx.full(logits.shape[:-1] + (V,), float(mx.min(logits).item()) - 20.0, dtype=mx.float32)
            idx_np = np.asarray(self.lm_head_keep_ids)
            full_np = np.asarray(full)
            full_np[..., idx_np] = np.asarray(logits)
            return mx.array(full_np)
        return logits

    def apply_lm_head(self, h: mx.array, return_compact: bool = False) -> mx.array:
        logits = self.lm_head(h).astype(mx.float32)
        if self._softcap > 0:
            logits = self._softcap * mx.tanh(logits * self._out_scale)
        else:
            logits = logits * self._out_scale
        if self.lm_head_keep_ids is not None and not return_compact:
            # Expand back to full vocab size only when caller asks for full logits (e.g. PPL).
            V = self.args.vocab_size
            K = int(self.lm_head_keep_ids.shape[0])
            full = mx.full(logits.shape[:-1] + (V,), float(mx.min(logits).item()) - 20.0, dtype=mx.float32)
            # Build scatter via row-wise index update
            idx_np = np.asarray(self.lm_head_keep_ids)
            full_np = np.asarray(full)
            full_np[..., idx_np] = np.asarray(logits)
            return mx.array(full_np)
        return logits

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Set[int]] = None,
    ):
        if capture_layers is not None:
            h, captured = self.model(
                inputs=inputs,
                cache=cache,
                input_embeddings=input_embeddings,
                capture_layers=capture_layers,
            )
            return self.apply_lm_head(h), captured
        h = self.model(inputs=inputs, cache=cache, input_embeddings=input_embeddings)
        return self.apply_lm_head(h)

    @property
    def layers(self):
        return self.model.layers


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


def build_script_keep_ids(tokenizer, vocab_size: int, special_start: int = 200000) -> List[int]:
    """Tokenizer-intrinsic Unicode script filter for untied lm_head (zero eval leakage)."""
    keep: List[int] = []
    upper = min(special_start, vocab_size)
    for idx in range(upper):
        if _is_latin_or_common(tokenizer.decode([idx])):
            keep.append(idx)
    for idx in range(upper, vocab_size):
        keep.append(idx)
    return keep


def _resolve_module(model: MuseGlimmerTextForCausalLM, prefix: str):
    """Map ModelOpt tensor prefix to the corresponding MLX submodule."""
    if prefix == "lm_head":
        return model.lm_head
    if prefix == "model.language_model.embed_tokens":
        return model.model.embed_tokens
    if prefix == "model.language_model.norm":
        return model.model.norm
    if prefix.startswith("model.language_model.layers."):
        parts = prefix.split(".")
        idx = int(parts[3])
        sub = parts[4:]
        mod = model.model.layers[idx]
        for s in sub:
            mod = getattr(mod, s)
        return mod
    return None


def load_muse_glimmer_nvfp4(
    model_dir: str | Path,
    tokenizer=None,
    fuse_projections: bool = False,
    trim_lm_head: bool = False,
    verbose: bool = True,
) -> MuseGlimmerTextForCausalLM:
    """Load Shards 1-4 of Muse-Glimmer-1.5-30B-NVFP4 directly into MLX with minimal peak RAM."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    args = MuseGlimmerTextArgs.from_config_dict(cfg)
    model = MuseGlimmerTextForCausalLM(args)

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index["weight_map"]
    text_shards = sorted(
        {
            sh
            for k, sh in weight_map.items()
            if k == "lm_head.weight"
            or k.startswith("lm_head.")
            or k.startswith("model.language_model.")
        }
    )

    if verbose:
        print(f"Loading {len(text_shards)} text shards from {model_dir.name}: {text_shards}")

    pending_triplets: Dict[str, Dict[str, mx.array]] = {}
    loaded_prefixes: Set[str] = set()
    loaded_norms: Set[str] = set()
    ignored_input_scales = 0
    raw_input_ln0_mean = None
    raw_final_norm_mean = None

    for sh in text_shards:
        raw = mx.load(str(model_dir / sh))
        if verbose:
            print(f"  Loaded {sh} ({len(raw)} tensors)")
        for key, tensor in raw.items():
            if not (key.startswith("lm_head.") or key.startswith("model.language_model.")):
                continue
            if key.endswith(".input_scale"):
                ignored_input_scales += 1
                continue

            if key.endswith(".weight_scale_2"):
                prefix, slot = key[: -len(".weight_scale_2")], "scale2"
            elif key.endswith(".weight_scale"):
                prefix, slot = key[: -len(".weight_scale")], "scale"
            elif key.endswith(".weight"):
                prefix, slot = key[: -len(".weight")], "weight"
            else:
                if verbose:
                    print(f"  [WARN] Unexpected text tensor: {key}")
                continue

            mod = _resolve_module(model, prefix)
            if mod is None:
                if verbose:
                    print(f"  [WARN] Unmapped prefix: {prefix}")
                continue

            if isinstance(mod, (CenteredRMSNorm, nn.RMSNorm)):
                w_bf16 = tensor.astype(mx.bfloat16)
                if prefix == "model.language_model.layers.0.input_layernorm":
                    raw_input_ln0_mean = float(mx.mean(tensor.astype(mx.float32)).item())
                elif prefix == "model.language_model.norm":
                    raw_final_norm_mean = float(mx.mean(tensor.astype(mx.float32)).item())
                if isinstance(mod, CenteredRMSNorm):
                    mod.set_raw_weight(w_bf16)
                else:
                    mod.weight = w_bf16
                mx.eval(mod.weight)
                loaded_norms.add(prefix)
            else:
                bucket = pending_triplets.setdefault(prefix, {})
                bucket[slot] = tensor
                if len(bucket) == 3:
                    mod.set_nvfp4(bucket["weight"], bucket["scale"], bucket["scale2"])
                    mx.eval(mod.weight, mod.scales, mod.weight_scale_2)
                    del pending_triplets[prefix]
                    loaded_prefixes.add(prefix)

        del raw
        gc.collect()
        mx.clear_cache()

    if pending_triplets:
        raise RuntimeError(f"Incomplete NVFP4 triplets remaining: {list(pending_triplets.keys())[:10]}")

    expected_nvfp4 = 2 + args.num_hidden_layers * 8  # embed + lm_head + 52 * (q,k,v,gate,o,gate_m,up_m,down_m)
    expected_norms = 1 + args.num_hidden_layers * 4
    if verbose:
        print(
            f"Weight check: nvfp4={len(loaded_prefixes)}/{expected_nvfp4}, "
            f"norms={len(loaded_norms)}/{expected_norms}, "
            f"ignored_input_scales={ignored_input_scales}"
        )
        print(
            f"Norm diagnostic: mean(layers.0.input_layernorm.raw)={raw_input_ln0_mean:.4f} (expect ~0.0), "
            f"mean(model.norm)={raw_final_norm_mean:.4f} (expect ~1.0)"
        )

    if len(loaded_prefixes) != expected_nvfp4 or len(loaded_norms) != expected_norms:
        raise RuntimeError(
            f"Tensor count mismatch: nvfp4 {len(loaded_prefixes)} vs {expected_nvfp4}, "
            f"norms {len(loaded_norms)} vs {expected_norms}"
        )

    if fuse_projections:
        fused_attn = 0
        fused_mlp = 0
        for idx, layer in enumerate(model.model.layers):
            if layer.self_attn.try_fuse_qkvg():
                fused_attn += 1
            if layer.mlp.try_fuse_gate_up():
                fused_mlp += 1
            if (idx + 1) % 8 == 0:
                mx.clear_cache()
        gc.collect()
        mx.clear_cache()
        if verbose:
            print(
                f"Fused projections: qkvg={fused_attn}/{args.num_hidden_layers}, "
                f"gate_up={fused_mlp}/{args.num_hidden_layers}"
            )

    if trim_lm_head:
        if tokenizer is None:
            raise ValueError("trim_lm_head=True requires tokenizer")
        keep_ids = build_script_keep_ids(tokenizer, args.vocab_size, special_start=args.bos_token_id)
        keep_arr = mx.array(keep_ids, dtype=mx.int32)
        old_bytes = model.lm_head.weight.nbytes + model.lm_head.scales.nbytes
        model.lm_head.weight = model.lm_head.weight[keep_arr]
        model.lm_head.scales = model.lm_head.scales[keep_arr]
        model.lm_head.out_features = len(keep_ids)
        model.lm_head_keep_ids = keep_arr
        mx.eval(model.lm_head.weight, model.lm_head.scales, model.lm_head_keep_ids)
        new_bytes = model.lm_head.weight.nbytes + model.lm_head.scales.nbytes
        gc.collect()
        mx.clear_cache()
        if verbose:
            print(
                f"Script-trimmed lm_head: {len(keep_ids)}/{args.vocab_size} kept "
                f"({100.0 * len(keep_ids) / args.vocab_size:.1f}%), "
                f"freed {(old_bytes - new_bytes) / 1e6:.1f} MB "
                f"({old_bytes / 1e6:.1f} -> {new_bytes / 1e6:.1f} MB)"
            )

    if verbose:
        from mlx.utils import tree_flatten

        total_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
        print(f"Total loaded model param bytes: {total_bytes / 1e9:.3f} GB ({total_bytes / 1024**3:.3f} GiB)")

    return model
