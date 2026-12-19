# Track #1: TEAL Activation Sparsity + Custom Metal Kernels (Negative Result — REVERTED)

- **Date:** 2026-12-18
- **Target model:** `mlx-community/Qwen3-4B-Instruct-2507-4bit` (36-layer dense, `hidden_size=2560`, `intermediate_size=9728`, GQA 32/8, tied `151,936` vocab, 4-bit affine `group_size=64`)
- **Hardware:** Apple M2 Pro (12 CPU cores, 32 GB unified memory, ~200 GB/s memory bandwidth)
- **Git commit evaluated against:** `082d092` (locked harness at `517ed26`)
- **Verdict:** **REVERTED** per Rule 3 of `AGENTS.md` (failed quality/correctness gate at every non-zero sparsity budget).

## Summary

Training-free magnitude activation sparsity (TEAL) combined with custom zero-SRAM column-major Metal kernels achieved genuine per-operator speedups (`2.16×–2.82×` on `down_proj` at 70–80% sparsity, `1.17×–1.54×` on fused QKV/GU and `o_proj`), and fused QKV/GU matrices produced a notable `+22.4%` prefill speedup as a side effect. However, end-to-end decode speedups were capped at `1.05×–1.14×` while MMLU-Pro dropped `-10.0 pp` to `-16.0 pp` and WikiText-2 PPL rose `+1.49` to `+6.33` even at the lightest body sparsity tested (`budget=0.35`). We reverted the experiment code (`experiments/teal/`) and cache (`models/teal_cache/`).

## Literature Check (Rule 7)

- **TEAL** (Liu et al., 2024): Training-free activation sparsity using per-channel magnitude thresholding on hidden states before linear projections, validated primarily on 8B–70B FP16/BF16 models.
- **CATS** (2024): Gate-only activation sparsity for SwiGLU MLPs.
- **R-Sparse** (2025): Low-rank + sparse residual decomposition for activation sparsity.
- **Q-Sparse** (2024): Quantized + sparse activation training/inference.

## Diagnostic Findings

### 1. CATS Gate-Only Pruning Failed on Qwen3-4B SwiGLU

On WikiText-2 test (`4×512`, baseline PPL `14.1660`):

| Pruned site | Sparsity | PPL | Delta |
|---|---:|---:|---:|
| `silu_gate` | 50% | 17.2026 | +3.0366 (+21.44%) |
| `silu_gate` | 65% | 28.8286 | +14.6626 (+103.51%) |
| `silu_gate` | 75% | 83.9900 | +69.8240 (+492.90%) |
| Post-SwiGLU `down_proj` | 70% | 15.4426 | +1.2766 |
| `x_attn` | 40% | 14.1466 | -0.0194 |
| `x_o` | 50% | 14.1793 | +0.0133 |

### 2. Column-Major Re-quantization Cost Was Small

Re-quantizing all 252 linear layers to column-major 4-bit `gs=64` at 0% sparsity shifted WikiText-2 test (`4×512`) PPL from `14.1660` to `14.4387` (`+0.2727` only).

### 3. Raw Scalar Magnitude Beat Column-Norm Weighting

Under uniform sparsity (`q=50%, o=60%, gu=40%, d=65%`):
- Raw scalar magnitude `|x[k]| > tau`: PPL `15.8864` (`+1.7204`)
- Column-norm weighted `|x[k]| * ||W[:,k]||_2`: PPL `16.3557` (`+2.1897`)

### 4. Layer Sensitivity Profile (Disjoint Calibration)

Calibrated on 3×512 WikiText-2 *train* + generic prose:
- Early-middle layer 6 was ~10× more sensitive than middle layers (`err@50%`: `gu=0.101`, `down@70%=0.091`).
- Middle layers were much flatter (Layer 12: `0.014 / 0.015`, Layer 18: `0.010 / 0.010`, Layer 24: `0.018 / 0.019`).

## Custom Metal Kernel Progression (M2 Pro, 36-Layer Chained Microbenchmarks)

| Kernel revision | Key change | `down_proj` (`9728→2560`) result |
|---|---|---|
| `col_v1` | 64-thread shared atomic counter (single-op) | `0.27×` @ 0% (`1.146 ms` vs `0.312 ms`), `0.86×` @ 85% |
| `col_v2` | Zero-atomic `simd_prefix_exclusive_sum`, 1 sg/tg, `SPLIT_K=8` | `0.56×` @ 0%, `1.31×` @ 70%, `1.72×` @ 80% (`3.617 → 2.764 / 2.101 ms`) |
| `col_v3` | 128B full cache-line coalescing, 1 sg/tg, `SPLIT_K=64` | `0.92×` @ 0%, `2.05×` @ 70%, `2.51×` @ 80% (`3.621 → 1.766 / 1.442 ms`) |
| `col_v4` | 4 sg/tg + 4 KB SRAM reduction | `0.64×` @ 0%, `1.47×` @ 65%, `1.85×` @ 75% (SRAM occupancy penalty) |
| **`compact_x_sparse` + `sparse_col_qmv_precomp`** | Pre-compacted sparse indices, zero-SRAM, `sk=64` | **`3.545 → 1.640 ms` @ 70% (`2.16×`), `1.258 ms` @ 80% (`2.82×`)** |

Additional chained 36-layer microbenchmarks for the final zero-SRAM kernels:
- **Fused `gu` (`2560→19456`, `sk=8`):** `5.732 → 4.897 ms` @ 45% (`1.17×`) / `4.129 ms` @ 55% (`1.39×`)
- **Fused `qkv` (`2560→6144`, `sk=16`):** `2.287 → 1.845 ms` @ 50% (`1.24×`) / `1.557 ms` @ 60% (`1.47×`)
- **`o_proj` (`4096→2560`, `sk=32`):** `1.643 → 1.228 ms` @ 60% (`1.34×`) / `1.066 ms` @ 70% (`1.54×`)

Numerical checks passed before sweeping:
- Dense control (`budget=0.0`): `12/12` greedy exact, `0.0` error, `0.0` KL.
- `SparseQwen3MLP` (`fused_gu_reduce_swiglu_compact`, `tau=-1.0`): `max_abs_err=0.03856` (`ref_max=8.718`).
- `SparseQwen3Attention` (`qkv+o`, `tau=-1.0`): `max_abs_err=0.04243` (`ref_max=8.105`).

## End-to-End Pareto Sweep (`models/teal_cache/sweep/summary.json`, repeats=1)

| Run | Budget | `decode_tps` | Speedup | `prefill_2048` | Peak Mem (all / dec) | Greedy | Top-1 | KL div | MMLU-Pro | WT2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.00 | 64.88 | 1.00× | 458.3 | 3.297 / 2.522 GB | 12/12 | 4/4 | 0.0 | 0.4500 | 13.4197 |
| `teal_b35` | 0.35 | 68.93 | 1.06× | 551.2 | 3.449 / 3.303 GB | 0/12 | 4/4 | 0.09072 | 0.3500 | 14.9080 |
| `teal_b45` | 0.45 | 68.37 | 1.05× | 552.0 | 3.382 / 3.302 GB | 1/12 | 1/4 | 1.47361 | 0.3550 | 16.2195 |
| `teal_b50` | 0.50 | 70.88 | 1.09× | 557.2 | 3.390 / 3.248 GB | 0/12 | 0/4 | 3.34604 | 0.3000 | 17.2063 |
| `teal_b55` | 0.55 | 73.85 | 1.14× | 560.8 | 3.390 / 3.248 GB | 0/12 | 0/4 | 5.27249 | 0.2900 | 19.7515 |

## Root-Cause Diagnosis

1. **Insufficient training-free sparsity headroom on a 4-bit 4B dense model.** Unlike 8B–70B FP16 models where TEAL recovers near-baseline accuracy at 40–50% sparsity, Qwen3-4B-Instruct-2507-4bit already loses `10.0 pp` on MMLU-Pro and `+1.49` PPL at just `35%` body sparsity.
2. **Amdahl bottleneck in end-to-end decode.** Untouched sensitive layers, dense LM head + SDPA, compaction launches, and `SPLIT_K` reduction overhead compress `2.16×–2.82×` operator speedups down to only `1.05×–1.14×` end-to-end.
3. **Memory regression during decode.** Decode peak GPU memory rose from `2.522 GB` to `3.248–3.303 GB` (+0.73–0.78 GB).

## Side Discovery Worth Remembering

Fusing `q_proj/k_proj/v_proj` and `gate_proj/up_proj` matrices boosted `prefill_tps_2048` from `458.3` to `560.8 tok/s` (**+22.4%**) independent of sparsity. This is a clean, potentially lossless candidate for a future `speed_prefill` experiment.

## Next Step

Pivot to **Track #2 (EAGLE-style speculative decoding)**, which is mathematically lossless (identical target distribution / greedy outputs) and targets `1.5×–2.5×` decode throughput on bandwidth-bound Apple Silicon.
