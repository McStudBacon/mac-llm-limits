"""Custom small-M Metal kernels for NVFP4 (group_size=16, E2M1 + E4M3FN + fp32 scale2).

Measured M2 Pro 52-layer verify latency (Muse-Glimmer-1.5-30B-NVFP4, fused + trimmed lm_head):
  M= 1: 103.8 ms (stock  97.1 ms) -> leave on stock MLX
  M= 4: 151.2 ms (stock 170.3 ms) -> 1.13x faster (26.5 max_tok/s)
  M= 6: 227.5 ms (stock ~548  ms) -> 2.41x faster (26.4 max_tok/s)
  M= 8: 310.6 ms (stock 545.5 ms) -> 1.76x faster (25.8 max_tok/s)
  M=10: 393.7 ms (stock ~547  ms) -> 1.39x faster (25.4 max_tok/s)
  M=12: 475.3 ms (stock 547.5 ms) -> 1.15x faster (25.2 max_tok/s)
  M=16: 670.0 ms (stock 549.2 ms) -> leave on stock MLX (29.1 max_tok/s)

Note: Constant-memory E2M1/E4M3 LUT v1 substantially beat zero-LUT branchless ALU v2
(e.g. M=8: 310.6 ms vs 451.9 ms; M=4: 151.2 ms vs 211.7 ms) because Apple Silicon caches
the small LUT tables well and v1 decodes X ONCE per K-group across all RR rows.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

_KERNEL_CACHE: Dict[Tuple, object] = {}


def _build_e4m3_lut_metal() -> str:
    vals: List[str] = []
    for u in range(256):
        s = -1.0 if (u >> 7) else 1.0
        e = (u >> 3) & 0xF
        m = u & 0x7
        if e == 15 and m == 7:
            v = 0.0
        elif e == 0:
            v = s * (2.0 ** -6) * (m / 8.0)
        else:
            v = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
        s_val = f"{v:.9g}"
        if "." not in s_val and "e" not in s_val and "E" not in s_val:
            s_val += ".0"
        vals.append(f"{s_val}f")
    lines = []
    for i in range(0, 256, 8):
        lines.append("    " + ", ".join(vals[i : i + 8]) + ",")
    return "\n".join(lines)


_NVFP4_LUT_HEADER = f"""
constant half E2M1_LUT[16] = {{
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
}};

constant float E4M3_LUT[256] = {{
{_build_e4m3_lut_metal()}
}};
"""


def make_nvfp4_qmv_seq(M: int, R: int = 2, NSG: int = 2):
    """Register-reusing zero-smem NVFP4 small-M kernel (half4 dot, float32 acc + scale2)."""
    key = ("NVFP4_LUT_H", M, R, NSG)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    src = f"""
    constexpr uint MM = {M};
    constexpr uint RR = {R};
    constexpr uint NSGG = {NSG};
    uint base_row = (threadgroup_position_in_grid.x * NSGG + simdgroup_index_in_threadgroup) * RR;
    uint lane = thread_index_in_simdgroup;
    if (base_row >= N) return;

    float acc[RR][MM];
    for (uint r = 0; r < RR; ++r)
        for (uint m = 0; m < MM; ++m)
            acc[r][m] = 0.0f;

    for (uint g = lane; g < N_GROUPS; g += 32) {{
        uint k0 = g << 4;
        uint kp = g << 1;

        half4 q0[RR], q1[RR], q2[RR], q3[RR];
        float sc[RR];
        for (uint r = 0; r < RR; ++r) {{
            uint row = base_row + r;
            if (row >= N) break;
            uint2 p = *(const device uint2*)(W + row * K_PACKED + kp);
            uint32_t p0 = p.x;
            uint32_t p1 = p.y;
            sc[r] = E4M3_LUT[S[row * N_GROUPS + g]];
            q0[r] = half4(E2M1_LUT[(p0      ) & 0xFu],
                          E2M1_LUT[(p0 >>  4) & 0xFu],
                          E2M1_LUT[(p0 >>  8) & 0xFu],
                          E2M1_LUT[(p0 >> 12) & 0xFu]);
            q1[r] = half4(E2M1_LUT[(p0 >> 16) & 0xFu],
                          E2M1_LUT[(p0 >> 20) & 0xFu],
                          E2M1_LUT[(p0 >> 24) & 0xFu],
                          E2M1_LUT[(p0 >> 28) & 0xFu]);
            q2[r] = half4(E2M1_LUT[(p1      ) & 0xFu],
                          E2M1_LUT[(p1 >>  4) & 0xFu],
                          E2M1_LUT[(p1 >>  8) & 0xFu],
                          E2M1_LUT[(p1 >> 12) & 0xFu]);
            q3[r] = half4(E2M1_LUT[(p1 >> 16) & 0xFu],
                          E2M1_LUT[(p1 >> 20) & 0xFu],
                          E2M1_LUT[(p1 >> 24) & 0xFu],
                          E2M1_LUT[(p1 >> 28) & 0xFu]);
        }}

        for (uint m = 0; m < MM; ++m) {{
            const device uint4* xp = (const device uint4*)(X + m * K + k0);
            uint4 raw0 = xp[0];
            uint4 raw1 = xp[1];
            ushort* u0 = (ushort*)&raw0;
            ushort* u1 = (ushort*)&raw1;
            half4 x0 = half4(half(as_type<float>(uint(u0[0]) << 16)),
                             half(as_type<float>(uint(u0[1]) << 16)),
                             half(as_type<float>(uint(u0[2]) << 16)),
                             half(as_type<float>(uint(u0[3]) << 16)));
            half4 x1 = half4(half(as_type<float>(uint(u0[4]) << 16)),
                             half(as_type<float>(uint(u0[5]) << 16)),
                             half(as_type<float>(uint(u0[6]) << 16)),
                             half(as_type<float>(uint(u0[7]) << 16)));
            half4 x2 = half4(half(as_type<float>(uint(u1[0]) << 16)),
                             half(as_type<float>(uint(u1[1]) << 16)),
                             half(as_type<float>(uint(u1[2]) << 16)),
                             half(as_type<float>(uint(u1[3]) << 16)));
            half4 x3 = half4(half(as_type<float>(uint(u1[4]) << 16)),
                             half(as_type<float>(uint(u1[5]) << 16)),
                             half(as_type<float>(uint(u1[6]) << 16)),
                             half(as_type<float>(uint(u1[7]) << 16)));
            for (uint r = 0; r < RR; ++r) {{
                uint row = base_row + r;
                if (row >= N) break;
                half d = (dot(q0[r], x0) + dot(q1[r], x1)) + (dot(q2[r], x2) + dot(q3[r], x3));
                acc[r][m] += sc[r] * float(d);
            }}
        }}
    }}

    float s2 = S2[0];
    for (uint r = 0; r < RR; ++r) {{
        uint row = base_row + r;
        if (row >= N) break;
        for (uint m = 0; m < MM; ++m) {{
            float tot = simd_sum(acc[r][m]) * s2;
            if (lane == 0) out[m * N + row] = bfloat16_t(tot);
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"nvfp4_qmv_lut_m{M}_r{R}_s{NSG}",
        input_names=["X", "W", "S", "S2"],
        output_names=["out"],
        source=src,
        header=_NVFP4_LUT_HEADER,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def default_cfg_for_m(M: int) -> Tuple[int, int]:
    """Tuned (R, NSG) per M bucket from [39936, 6656] sweep."""
    if M <= 4:
        return (2, 4)
    return (2, 2)


class FastNVFP4Linear(nn.Module):
    """Wraps NVFP4Linear; dispatches custom Metal kernel when M = prod(x.shape[:-1]) is in kerns."""

    def __init__(self, orig: nn.Module, kerns: Dict[int, Tuple[object, int, int]]):
        super().__init__()
        self.orig = orig
        self._kerns = kerns
        self._N = int(orig.out_features)
        self._K = int(orig.in_features)
        self._KP = int(orig.weight.shape[1])
        self._NG = int(orig.scales.shape[1])
        self._s2 = orig.weight_scale_2.reshape(1).astype(mx.float32)

    @property
    def weight(self):
        return self.orig.weight

    @property
    def scales(self):
        return self.orig.scales

    @property
    def weight_scale_2(self):
        return self.orig.weight_scale_2

    @property
    def out_features(self):
        return self.orig.out_features

    @property
    def in_features(self):
        return self.orig.in_features

    def post_scale_forward(self, x: mx.array) -> mx.array:
        return self.orig.post_scale_forward(x)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 3 and x.dtype == mx.bfloat16:
            M = int(x.shape[0]) * int(x.shape[1])
            spec = self._kerns.get(M)
            if spec is not None:
                kern, rows_per_tg, threads_per_tg = spec
                tgs = (self._N + rows_per_tg - 1) // rows_per_tg
                out = kern(
                    inputs=[x.reshape(M, self._K), self.orig.weight, self.orig.scales, self._s2],
                    template=[
                        ("N", self._N),
                        ("K", self._K),
                        ("K_PACKED", self._KP),
                        ("N_GROUPS", self._NG),
                    ],
                    grid=(tgs * threads_per_tg, 1, 1),
                    threadgroup=(threads_per_tg, 1, 1),
                    output_shapes=[(M, self._N)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                return out.reshape(x.shape[0], x.shape[1], self._N)
        return self.orig(x)


def patch_nvfp4_fast_seq(
    root: nn.Module,
    seq_lens: Iterable[int] = tuple(range(2, 13)),
    cfg_map: Optional[Dict[int, Tuple[int, int]]] = None,
) -> int:
    """Recursively patch all NVFP4Linear submodules (works on target AND DFlash-2 drafter).

    Default `seq_lens = (2..12)` leaves M==1 and M>=13 on stock MLX (where stock qmm wins at M=16).
    """
    from model import NVFP4Linear

    kerns: Dict[int, Tuple[object, int, int]] = {}
    for m in seq_lens:
        m = int(m)
        r, nsg = cfg_map[m] if (cfg_map and m in cfg_map) else default_cfg_for_m(m)
        kern = make_nvfp4_qmv_seq(m, R=r, NSG=nsg)
        kerns[m] = (kern, nsg * r, nsg * 32)

    patched = 0

    def _walk(mod):
        nonlocal patched
        if isinstance(mod, nn.Module):
            for k, v in list(mod.items()):
                if isinstance(v, FastNVFP4Linear):
                    mod[k] = FastNVFP4Linear(v.orig, kerns)
                    patched += 1
                elif isinstance(v, NVFP4Linear):
                    mod[k] = FastNVFP4Linear(v, kerns)
                    patched += 1
                elif isinstance(v, list):
                    for item in v:
                        _walk(item)
                elif isinstance(v, nn.Module):
                    _walk(v)

    _walk(root)
    return patched
