"""Custom register-reusing Metal qmv_multi kernel for batched 4-bit decode on M2 Pro.

Stock MLX `quantized_matmul` hits a dispatch cliff at B=2..8:
- B=1: 14.61 ms (1.00x)
- B=2: 22.39 ms (1.53x)
- B=4: 42.36 ms (2.90x — runs qmv 4x!)
- B=8: 84.59 ms (5.50x — switches to BM=32 qmm)
- B=16: 90.58 ms (5.89x)

`qmv_multi` loads X[0..B-1] once into registers (128-bit vectorized uint4 loads) per
R=2 output rows and reads each 4-bit weight ONCE, cutting full-model B=4 decode from
42.36 ms -> 28.67 ms (1.48x faster than stock MLX, only 1.96x of B=1).
Leaves B=1 and prefill (L > 1) 100% untouched (bit-identical to stock MLX).
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import mlx.core as mx
import mlx.nn as nn

_KERNEL_CACHE: Dict[Tuple[int, int], object] = {}


def make_qmv_multi(B: int, R: int = 2):
    """Compile (or fetch cached) Metal qmv_multi kernel for batch B and rows-per-simdgroup R."""
    key = (B, R)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    src = f"""
    constexpr uint BB = {B};
    constexpr uint RR = {R};
    uint base_row = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * RR;
    uint lane = thread_index_in_simdgroup;
    if (base_row >= N) return;

    float acc[RR][BB];
    for (uint r = 0; r < RR; ++r)
        for (uint b = 0; b < BB; ++b)
            acc[r][b] = 0.0f;

    for (uint kp = lane; kp < K_PACKED; kp += 32) {{
        uint g = kp >> 3;
        uint k0 = kp << 3;
        float xv[BB][8];
        float xsum[BB];
        for (uint b = 0; b < BB; ++b) {{
            uint4 raw = *(const device uint4*)(X + b * K + k0);
            ushort* u = (ushort*)&raw;
            float s = 0.0f;
            for (uint j = 0; j < 8; ++j) {{
                float v = as_type<float>(uint(u[j]) << 16);
                xv[b][j] = v;
                s += v;
            }}
            xsum[b] = s;
        }}
        for (uint r = 0; r < RR; ++r) {{
            uint row = base_row + r;
            if (row >= N) break;
            uint32_t packed = W[row * K_PACKED + kp];
            float sc = as_type<float>(uint(S[row * N_GROUPS + g]) << 16);
            float bi = as_type<float>(uint(B_BIAS[row * N_GROUPS + g]) << 16);
            float q0 = float((packed      ) & 0xFu);
            float q1 = float((packed >>  4) & 0xFu);
            float q2 = float((packed >>  8) & 0xFu);
            float q3 = float((packed >> 12) & 0xFu);
            float q4 = float((packed >> 16) & 0xFu);
            float q5 = float((packed >> 20) & 0xFu);
            float q6 = float((packed >> 24) & 0xFu);
            float q7 = float((packed >> 28) & 0xFu);
            for (uint b = 0; b < BB; ++b) {{
                float dot = q0 * xv[b][0] + q1 * xv[b][1] + q2 * xv[b][2] + q3 * xv[b][3]
                          + q4 * xv[b][4] + q5 * xv[b][5] + q6 * xv[b][6] + q7 * xv[b][7];
                acc[r][b] += sc * dot + bi * xsum[b];
            }}
        }}
    }}
    for (uint r = 0; r < RR; ++r) {{
        uint row = base_row + r;
        if (row >= N) break;
        for (uint b = 0; b < BB; ++b) {{
            float tot = simd_sum(acc[r][b]);
            if (lane == 0) out[b * N + row] = bfloat16_t(tot);
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"qmv_multi_b{B}_r{R}",
        input_names=["X", "W", "S", "B_BIAS"],
        output_names=["out"],
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


class FastBatchLinear(nn.Module):
    """Dispatches custom Metal qmv_multi ONLY for decode L==1, B in kerns."""

    def __init__(self, orig: nn.Module, kerns: Dict[int, Tuple[object, int]]):
        super().__init__()
        self.orig = orig
        self._kerns = kerns
        self._N, self._KP = int(orig.weight.shape[0]), int(orig.weight.shape[1])
        self._K = self._KP * 8
        self._NG = int(orig.scales.shape[1])
        self._s_u16 = orig.scales.view(mx.uint16)
        self._b_u16 = orig.biases.view(mx.uint16)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 3 and x.shape[1] == 1 and x.shape[0] in self._kerns:
            B = int(x.shape[0])
            kern, R = self._kerns[B]
            x2 = x.reshape(B, self._K)
            tgs = (self._N + (2 * R) - 1) // (2 * R)
            out = kern(
                inputs=[x2, self.orig.weight, self._s_u16, self._b_u16],
                template=[
                    ("N", self._N),
                    ("K", self._K),
                    ("K_PACKED", self._KP),
                    ("N_GROUPS", self._NG),
                ],
                grid=(tgs * 64, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(B, self._N)],
                output_dtypes=[mx.bfloat16],
            )[0]
            return out.reshape(B, 1, self._N)
        return self.orig(x)


def patch_model_for_fast_batch(
    model: nn.Module,
    batch_sizes: Iterable[int] = (2, 4),
    rows_per_sg: int = 2,
) -> int:
    """Patch all 4-bit quantized linear layers + tied LM head for fast small-batch decode."""
    if getattr(model, "_qmv_multi_patched", False):
        return 0
    kerns = {int(b): (make_qmv_multi(int(b), rows_per_sg), rows_per_sg) for b in batch_sizes}
    n_patched = 0
    for layer in model.model.layers:
        for mod, attr in (
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"),
            (layer.mlp, "up_proj"),
            (layer.mlp, "down_proj"),
        ):
            orig = getattr(mod, attr)
            if isinstance(orig, FastBatchLinear):
                continue
            if getattr(orig, "bits", None) == 4 and getattr(orig, "group_size", None) == 64:
                setattr(mod, attr, FastBatchLinear(orig, kerns))
                n_patched += 1

    emb = model.model.embed_tokens
    if getattr(emb, "bits", None) == 4 and getattr(emb, "group_size", None) == 64:
        emb_s_u16 = emb.scales.view(mx.uint16)
        emb_b_u16 = emb.biases.view(mx.uint16)
        orig_as_lin = emb.as_linear
        N_v, KP_v = int(emb.weight.shape[0]), int(emb.weight.shape[1])
        NG_v = int(emb.scales.shape[1])

        def fast_as_linear(x: mx.array) -> mx.array:
            if x.ndim == 3 and x.shape[1] == 1 and x.shape[0] in kerns:
                B = int(x.shape[0])
                kern, R = kerns[B]
                tgs = (N_v + (2 * R) - 1) // (2 * R)
                out = kern(
                    inputs=[x.reshape(B, KP_v * 8), emb.weight, emb_s_u16, emb_b_u16],
                    template=[
                        ("N", N_v),
                        ("K", KP_v * 8),
                        ("K_PACKED", KP_v),
                        ("N_GROUPS", NG_v),
                    ],
                    grid=(tgs * 64, 1, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(B, N_v)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                return out.reshape(B, 1, N_v)
            return orig_as_lin(x)

        emb.as_linear = fast_as_linear
        n_patched += 1

    model._qmv_multi_patched = True
    return n_patched

