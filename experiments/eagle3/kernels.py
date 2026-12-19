"""Custom small-M Metal kernels for 4-bit (group_size=64) speculative verification on M2 Pro.

Stock MLX `quantized_matmul` hits a severe cliff at small sequence lengths M=2..8:
  T=1: 16.23 ms (1.00x)
  T=2: 24.27 ms (1.50x)
  T=3: 35.39 ms (2.18x)
  T=4: 45.43 ms (2.80x)
  T=5: 55.53 ms (3.42x)
  T=6: 87.40 ms (5.39x — switches to BM=32 qmm)
  T=8: 88.17 ms (5.43x)

`qmv_seq_a2_half` / `qmv_seq_a2_float` preload X[0..M-1, k0:k0+8] into registers once
per K-step and stream each 4-bit weight word ONCE across all M tokens with zero
threadgroup memory and zero barriers:
  M=2: ~20.1 ms (R=4, NSG=2)  vs stock 24.3 ms (1.21x)
  M=3: ~24.2 ms (R=4, NSG=2)  vs stock 35.4 ms (1.46x)
  M=4: ~28.7 ms (R=4, NSG=2)  vs stock 45.4 ms (1.58x)
  M=5: ~35.0 ms (R=2, NSG=2)  vs stock 55.5 ms (1.59x)
  M=6: ~39.4 ms (R=2, NSG=2)  vs stock 87.4 ms (2.22x)
  M=8: ~50.1 ms (R=2, NSG=2)  vs stock 88.2 ms (1.76x)

Leaves M==1 and M > max_m untouched (exact stock MLX path).
"""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

_KERNEL_CACHE: Dict[Tuple, object] = {}


def make_qmv_seq_half(M: int, R: int = 2, NSG: int = 2):
    """Register-preloaded zero-smem kernel using half4 dot products + float32 accumulation."""
    key = ("A2H", M, R, NSG)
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

    for (uint kp = lane; kp < K_PACKED; kp += 32) {{
        uint g = kp >> 3;
        uint k0 = kp << 3;
        half4 xv0[MM], xv1[MM];
        half xsum[MM];
        for (uint m = 0; m < MM; ++m) {{
            uint4 raw = *(const device uint4*)(X + m * K + k0);
            ushort* u = (ushort*)&raw;
            half4 a = half4(half(as_type<float>(uint(u[0]) << 16)),
                            half(as_type<float>(uint(u[1]) << 16)),
                            half(as_type<float>(uint(u[2]) << 16)),
                            half(as_type<float>(uint(u[3]) << 16)));
            half4 b = half4(half(as_type<float>(uint(u[4]) << 16)),
                            half(as_type<float>(uint(u[5]) << 16)),
                            half(as_type<float>(uint(u[6]) << 16)),
                            half(as_type<float>(uint(u[7]) << 16)));
            xv0[m] = a;
            xv1[m] = b;
            half4 s = a + b;
            xsum[m] = (s.x + s.y) + (s.z + s.w);
        }}
        for (uint r = 0; r < RR; ++r) {{
            uint row = base_row + r;
            if (row >= N) break;
            uint32_t packed = W[row * K_PACKED + kp];
            float sc = as_type<float>(uint(S[row * N_GROUPS + g]) << 16);
            float bi = as_type<float>(uint(B_BIAS[row * N_GROUPS + g]) << 16);
            half4 q0 = half4(half((packed      ) & 0xFu),
                             half((packed >>  4) & 0xFu),
                             half((packed >>  8) & 0xFu),
                             half((packed >> 12) & 0xFu));
            half4 q1 = half4(half((packed >> 16) & 0xFu),
                             half((packed >> 20) & 0xFu),
                             half((packed >> 24) & 0xFu),
                             half((packed >> 28) & 0xFu));
            for (uint m = 0; m < MM; ++m) {{
                half d = dot(q0, xv0[m]) + dot(q1, xv1[m]);
                acc[r][m] += sc * float(d) + bi * float(xsum[m]);
            }}
        }}
    }}
    for (uint r = 0; r < RR; ++r) {{
        uint row = base_row + r;
        if (row >= N) break;
        for (uint m = 0; m < MM; ++m) {{
            float tot = simd_sum(acc[r][m]);
            if (lane == 0) out[m * N + row] = bfloat16_t(tot);
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"qmv_seq_a2h_m{M}_r{R}_s{NSG}",
        input_names=["X", "W", "S", "B_BIAS"],
        output_names=["out"],
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def make_qmv_seq_float(M: int, R: int = 2, NSG: int = 2):
    """Register-preloaded zero-smem kernel using exact float32 dot products + float32 accumulation."""
    key = ("A2F", M, R, NSG)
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

    for (uint kp = lane; kp < K_PACKED; kp += 32) {{
        uint g = kp >> 3;
        uint k0 = kp << 3;
        float xv[MM][8];
        float xsum[MM];
        for (uint m = 0; m < MM; ++m) {{
            uint4 raw = *(const device uint4*)(X + m * K + k0);
            ushort* u = (ushort*)&raw;
            float s = 0.0f;
            for (uint j = 0; j < 8; ++j) {{
                float v = as_type<float>(uint(u[j]) << 16);
                xv[m][j] = v;
                s += v;
            }}
            xsum[m] = s;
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
            for (uint m = 0; m < MM; ++m) {{
                float dot = q0 * xv[m][0] + q1 * xv[m][1] + q2 * xv[m][2] + q3 * xv[m][3]
                          + q4 * xv[m][4] + q5 * xv[m][5] + q6 * xv[m][6] + q7 * xv[m][7];
                acc[r][m] += sc * dot + bi * xsum[m];
            }}
        }}
    }}
    for (uint r = 0; r < RR; ++r) {{
        uint row = base_row + r;
        if (row >= N) break;
        for (uint m = 0; m < MM; ++m) {{
            float tot = simd_sum(acc[r][m]);
            if (lane == 0) out[m * N + row] = bfloat16_t(tot);
        }}
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"qmv_seq_a2f_m{M}_r{R}_s{NSG}",
        input_names=["X", "W", "S", "B_BIAS"],
        output_names=["out"],
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def default_r_for_m(M: int) -> int:
    return 4 if M <= 4 else 2


class FastSeqLinear(nn.Module):
    """Dispatches custom Metal kernel when M = prod(x.shape[:-1]) is in kerns."""

    def __init__(self, orig: nn.Module, kerns: Dict[int, Tuple[object, int, int]]):
        """kerns[M] = (kernel, rows_per_tg, threads_per_tg)."""
        super().__init__()
        self.orig = orig
        self._kerns = kerns
        self._N, self._KP = int(orig.weight.shape[0]), int(orig.weight.shape[1])
        self._K = self._KP * 8
        self._NG = int(orig.scales.shape[1])
        self._s_u16 = orig.scales.view(mx.uint16)
        self._b_u16 = orig.biases.view(mx.uint16)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 3:
            M = int(x.shape[0]) * int(x.shape[1])
            spec = self._kerns.get(M)
            if spec is not None:
                kern, rows_per_tg, threads_per_tg = spec
                tgs = (self._N + rows_per_tg - 1) // rows_per_tg
                out = kern(
                    inputs=[x.reshape(M, self._K), self.orig.weight, self._s_u16, self._b_u16],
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


def patch_model_for_fast_seq(
    model: nn.Module,
    seq_lens: Iterable[int] = (2, 3, 4, 5, 6, 7, 8),
    dtype: str = "float",
    rows_per_sg: Optional[int] = None,
    num_sg: int = 2,
) -> int:
    """Patch all 252 4-bit transformer linears + tied LM head for fast small-M verify."""
    kerns: Dict[int, Tuple[object, int, int]] = {}
    for m in seq_lens:
        m = int(m)
        r = rows_per_sg if rows_per_sg is not None else default_r_for_m(m)
        if dtype == "half":
            kern = make_qmv_seq_half(m, R=r, NSG=num_sg)
        elif dtype == "float":
            kern = make_qmv_seq_float(m, R=r, NSG=num_sg)
        else:
            raise ValueError(f"Unknown dtype={dtype!r}")
        kerns[m] = (kern, num_sg * r, num_sg * 32)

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
            cur = getattr(mod, attr)
            orig = cur.orig if isinstance(cur, FastSeqLinear) else cur
            if getattr(orig, "bits", None) == 4 and getattr(orig, "group_size", None) == 64:
                setattr(mod, attr, FastSeqLinear(orig, kerns))
                n_patched += 1

    emb = model.model.embed_tokens
    if getattr(emb, "bits", None) == 4 and getattr(emb, "group_size", None) == 64:
        emb_s_u16 = emb.scales.view(mx.uint16)
        emb_b_u16 = emb.biases.view(mx.uint16)
        orig_as_lin = getattr(emb, "_orig_as_linear", emb.as_linear)
        emb._orig_as_linear = orig_as_lin
        N_v, KP_v = int(emb.weight.shape[0]), int(emb.weight.shape[1])
        NG_v = int(emb.scales.shape[1])

        def fast_as_linear(x: mx.array) -> mx.array:
            if x.ndim == 3:
                M = int(x.shape[0]) * int(x.shape[1])
                spec = kerns.get(M)
                if spec is not None:
                    kern, rows_per_tg, threads_per_tg = spec
                    tgs = (N_v + rows_per_tg - 1) // rows_per_tg
                    out = kern(
                        inputs=[x.reshape(M, KP_v * 8), emb.weight, emb_s_u16, emb_b_u16],
                        template=[
                            ("N", N_v),
                            ("K", KP_v * 8),
                            ("K_PACKED", KP_v),
                            ("N_GROUPS", NG_v),
                        ],
                        grid=(tgs * threads_per_tg, 1, 1),
                        threadgroup=(threads_per_tg, 1, 1),
                        output_shapes=[(M, N_v)],
                        output_dtypes=[mx.bfloat16],
                    )[0]
                    return out.reshape(x.shape[0], x.shape[1], N_v)
            return orig_as_lin(x)

        emb.as_linear = fast_as_linear
        n_patched += 1

    model._qmv_seq_patched = True
    return n_patched


def main():
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-4bit")
    base_prompt = mx.array([[100 + (i % 50) for i in range(128)]], dtype=mx.int32)

    # Stock T=1 causal reference
    seq = [200 + i * 7 for i in range(8)]
    rc = make_prompt_cache(model)
    mx.eval(model(base_prompt, cache=rc))
    refs = []
    for tok in seq:
        o = model(mx.array([[tok]], dtype=mx.int32), cache=rc)
        mx.eval(o)
        refs.append(o[0, 0].astype(mx.float32))
    ref_s = mx.stack(refs, axis=0)

    stock = {2: 24.27, 3: 35.39, 4: 45.43, 5: 55.53, 6: 87.40, 8: 88.17}
    print(f"{'M':>3s} | {'float_ms':>8s} | {'half_ms':>8s} | {'stock':>7s} | {'f_err':>7s} | {'f_arg':>5s} | {'h_err':>7s} | {'h_arg':>5s}")
    print("-" * 72)
    for M in [2, 3, 4, 5, 6, 8]:
        row = {}
        for dt in ["float", "half"]:
            patch_model_for_fast_seq(model, seq_lens=(M,), dtype=dt)
            c = make_prompt_cache(model)
            mx.eval(model(base_prompt, cache=c))
            x = mx.array([seq[:M]], dtype=mx.int32)
            for _ in range(3):
                o = model(x, cache=c)
                mx.eval(o)
                for k in c:
                    k.trim(M)
            ts = []
            for _ in range(8):
                t0 = time.perf_counter()
                o = model(x, cache=c)
                mx.eval(o)
                ts.append((time.perf_counter() - t0) * 1000.0)
                for k in c:
                    k.trim(M)
            med = sorted(ts)[len(ts) // 2]
            o_f = o[0].astype(mx.float32)
            diff = mx.abs(o_f - ref_s[:M])
            me = float(mx.max(diff).item())
            ar = mx.argmax(ref_s[:M], axis=-1).tolist()
            ag = mx.argmax(o_f, axis=-1).tolist()
            am = sum(a == b for a, b in zip(ar, ag))
            row[dt] = (med, me, am)
        fm, fe, fa = row["float"]
        hm, he, ha = row["half"]
        print(f"{M:3d} | {fm:8.2f} | {hm:8.2f} | {stock[M]:7.2f} | {fe:7.4f} | {fa}/{M:<3d} | {he:7.4f} | {ha}/{M:<3d}")


if __name__ == "__main__":
    main()
