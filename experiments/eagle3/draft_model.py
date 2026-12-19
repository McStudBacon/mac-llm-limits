"""MLX implementation of EAGLE-3 (LlamaForCausalLMEagle3) draft head for Qwen3-4B-Instruct-2507.

Matches the 15-tensor safetensors layout exported by SpecForge / SGLang:
  - fc.weight: [2560, 7680]
  - midlayer.input_layernorm.weight: [2560]
  - midlayer.hidden_norm.weight: [2560]
  - midlayer.self_attn.{q,k,v}_proj.weight: input dim = 2 * 2560 = 5120
  - midlayer.self_attn.o_proj.weight: [2560, 4096]
  - midlayer.post_attention_layernorm.weight: [2560]
  - midlayer.mlp.{gate,up}_proj.weight: [9728, 2560]
  - midlayer.mlp.down_proj.weight: [2560, 9728]
  - norm.weight: [2560]
  - lm_head.weight: [32000, 2560]
  - d2t: int64 [32000]  (draft-to-target token id mapping / offset)
  - t2d: bool [151936]  (target-to-draft presence mask, unused during inference)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache


def target_forward_with_aux(
    target_model: nn.Module,
    inputs: mx.array,
    cache=None,
    aux_layers: Tuple[int, int, int] = (1, 17, 32),
) -> Tuple[mx.array, mx.array]:
    """Run target Qwen3 model and capture 3 intermediate hidden states for EAGLE-3.

    aux_layers uses 0-indexed layer indices whose OUTPUT (post-residual hidden state)
    is captured. Note: SGLang's pre-layer `(2, 18, 33)` equals post-layer `(1, 17, 32)`.
    Returns:
      logits: [B, L, V]
      h_aux:  [B, L, 3 * H]
    """
    backbone = target_model.model
    h = backbone.embed_tokens(inputs)
    if cache is None:
        cache = [None] * len(backbone.layers)
    mask = create_attention_mask(h, cache[0])

    a0, a1, a2 = aux_layers
    captured = []
    for i, (layer, c) in enumerate(zip(backbone.layers, cache)):
        h = layer(h, mask, c)
        if i == a0 or i == a1 or i == a2:
            captured.append(h)

    h_norm = backbone.norm(h)
    if target_model.args.tie_word_embeddings:
        logits = backbone.embed_tokens.as_linear(h_norm)
    else:
        logits = target_model.lm_head(h_norm)

    h_aux = mx.concatenate(captured, axis=-1)
    return logits, h_aux


class Eagle3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2560,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rope_theta: float = 1_000_000.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        in_dim = hidden_size * 2
        self.q_proj = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=False, base=rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if cache is not None:
            offset = cache.offset
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)

        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class Eagle3MLP(nn.Module):
    def __init__(self, hidden_size: int = 2560, intermediate_size: int = 9728):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        H = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = nn.RMSNorm(H, eps=eps)
        self.hidden_norm = nn.RMSNorm(H, eps=eps)
        self.self_attn = Eagle3Attention(
            hidden_size=H,
            num_heads=int(cfg["num_attention_heads"]),
            num_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim", H // int(cfg["num_attention_heads"]))),
            rope_theta=float(cfg.get("rope_theta", 1_000_000.0)),
        )
        self.post_attention_layernorm = nn.RMSNorm(H, eps=eps)
        self.mlp = Eagle3MLP(
            hidden_size=H,
            intermediate_size=int(cfg["intermediate_size"]),
        )

    def __call__(
        self,
        embeds: mx.array,
        hidden: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
        cat_order: str = "emb_hidden",
        residual_mode: str = "hidden",
    ) -> mx.array:
        residual = hidden if residual_mode == "hidden" else embeds
        e_norm = self.input_layernorm(embeds)
        h_norm = self.hidden_norm(hidden)
        if cat_order == "emb_hidden":
            x = mx.concatenate([e_norm, h_norm], axis=-1)
        elif cat_order == "hidden_emb":
            x = mx.concatenate([h_norm, e_norm], axis=-1)
        else:
            raise ValueError(f"Unknown cat_order={cat_order!r}")

        h = residual + self.self_attn(x, mask=mask, cache=cache)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Eagle3DraftModel(nn.Module):
    """Single-layer EAGLE-3 draft head with compressed 32k vocabulary."""

    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        H = int(cfg["hidden_size"])
        V_draft = int(cfg.get("draft_vocab_size", cfg["vocab_size"]))
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.fc = nn.Linear(H * 3, H, bias=False)
        self.midlayer = Eagle3DecoderLayer(cfg)
        self.norm = nn.RMSNorm(H, eps=eps)
        self.lm_head = nn.Linear(H, V_draft, bias=False)

        # Registered after loading checkpoint
        self.d2t: Optional[mx.array] = None
        self.draft_to_target: Optional[mx.array] = None
        self.d2t_mode: str = "offset"
        self.cat_order: str = "emb_hidden"
        self.residual_mode: str = "hidden"
        self.aux_layers: Tuple[int, int, int] = (1, 17, 32)

    def forward_step(
        self,
        embeds: mx.array,
        hidden: mx.array,
        cache: Optional[KVCache] = None,
        is_first: bool = True,
        mask: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Run EAGLE-3 midlayer and return (logits [B, L, V_draft], hidden_out [B, L, H])."""
        if is_first:
            hidden = self.fc(hidden)
        if mask is None:
            mask = create_attention_mask(hidden, cache)
        h_out = self.midlayer(
            embeds=embeds,
            hidden=hidden,
            mask=mask,
            cache=cache,
            cat_order=self.cat_order,
            residual_mode=self.residual_mode,
        )
        logits = self.lm_head(self.norm(h_out))
        return logits, h_out

    def map_draft_to_target(self, draft_ids: mx.array) -> mx.array:
        return self.draft_to_target[draft_ids]


def load_eagle3_draft(
    draft_dir: str | Path,
    draft_bits: Optional[int] = None,
    group_size: int = 64,
    aux_layers: Tuple[int, int, int] = (1, 17, 32),
    cat_order: str = "emb_hidden",
    residual_mode: str = "hidden",
    d2t_mode: str = "offset",
) -> Eagle3DraftModel:
    draft_path = Path(draft_dir)
    cfg = json.loads((draft_path / "config.json").read_text(encoding="utf-8"))
    weights = mx.load(str(draft_path / "model.safetensors"))

    draft = Eagle3DraftModel(cfg)
    d2t_raw = weights.pop("d2t")
    weights.pop("t2d", None)

    # Convert remaining weights to nested parameter tree
    items = [(k, v.astype(mx.bfloat16) if v.dtype != mx.bfloat16 else v) for k, v in weights.items()]
    draft.load_weights(items, strict=True)

    if draft_bits is not None:
        nn.quantize(
            draft,
            group_size=group_size,
            bits=draft_bits,
            class_predicate=lambda _p, m: isinstance(m, nn.Linear),
        )

    d2t_i32 = d2t_raw.astype(mx.int32)
    draft.d2t = d2t_i32
    V_draft = int(d2t_i32.shape[0])
    if d2t_mode == "offset":
        draft.draft_to_target = (mx.arange(V_draft, dtype=mx.int32) + d2t_i32).astype(mx.int32)
    elif d2t_mode == "direct":
        draft.draft_to_target = d2t_i32
    else:
        raise ValueError(f"Unknown d2t_mode={d2t_mode!r}")

    draft.d2t_mode = d2t_mode
    draft.cat_order = cat_order
    draft.residual_mode = residual_mode
    draft.aux_layers = aux_layers
    mx.eval(draft.parameters(), draft.d2t, draft.draft_to_target)
    return draft
