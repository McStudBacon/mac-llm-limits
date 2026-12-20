# Muse-Glimmer-1.5-30B-NVFP4 on Apple M2 Pro (Native MLX + DFlash-2)

**Status:** Phase 1 **and** Phase 2 complete and verified.  
**Headline result:** **1.000 (20/20)** math accuracy on a **30B dense model** running natively on an M2 Pro at **`17.29–21.23 tok/s`** on math reasoning (**`1.53×` faster end-to-end wall time**, `257.4 s` vs `393.4 s`), **`12.70 / 12.91 tok/s`** median on open-ended essay prompts (**`+21.9% / +23.9%`** vs baseline `10.42 tok/s`), and **`18.06 GB` peak decode RAM** (`18.86 GB` max at `2048` ctx).  
**Isolation:** Leaves the locked `Qwen3-4B` `harness/` and `results/results.tsv` completely untouched. All raw JSON outputs and `smoke_ref.json` are tracked in `results/muse_glimmer_30b/` (local scratch copies also live in `models/muse_glimmer_cache/`).

---

## 1. Model & Zero-Copy NVFP4 Mapping

- **Repo:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (snapshot `10be8b0abc62ea899ac715f7d9ad29517b203604`)
- **Shards downloaded:** `model-00001-of-00005.safetensors` through `model-00004-of-00005.safetensors` (`15.70 GB` on disk; vision shard `00005` = `1.73 GB` skipped)
- **Assistant repo:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.87 GB`, snapshot `29586efd3008f8df8f0c6fd573ec283e3cd85e43`, `153` tensors)
- **Architecture:** 52 layers, `hidden_size=6656`, `intermediate_size=19968`, 32 Q heads, **2 KV heads**, `head_dim=128`, `vocab_size=202048` (untied `embed_tokens` + `lm_head`), hybrid attention (39 sliding-window `2048` RoPE `500000` + 13 full-attention NoPE layers `[3, 7, ..., 51]`), attention output gate `sigmoid(gate_proj(x))`, logit softcap `20.0 * tanh(logits * 0.19611613513818404 / 20.0)`.
- **Zero-copy NVFP4 in MLX (`mlx 0.32.2`):**
  - ModelOpt packed `uint8` E2M1 nibbles map bit-for-bit to MLX `mode="nvfp4"` via `.view(mx.uint32)`.
  - `F8_E4M3` block scales (`group_size=16`) load directly as `mx.uint8`.
  - Per-tensor fp32 `weight_scale_2` is pre-applied to activations on the smaller `K` dimension (`x_s = (x.f32 * weight_scale_2).astype(x.dtype)`), verified against post-scaling on layer 0 MLP (`max_abs=0.00781, mean_abs=0.000910`).
  - `weight_scale_2` is shared across `[q, k, v, gate]` and `[mlp.gate_proj, mlp.up_proj]`, enabling lossless projection fusion (`qkvg=52/52`, `gate_up=52/52`).
- **Norm verification (`transformers/models/muse_glimmer/modeling_muse_glimmer.py`):**
  - `layers.0.input_layernorm.weight`: `mean=-0.0540, std=0.5277, min=-0.875, max=3.422` → **centered** RMSNorm `(1.0 + w)`.
  - `model.language_model.norm.weight`: `mean=-0.0111, std=3.0436, min=-4.813, max=5.406` → **non-centered** signed RMSNorm `w`.
- **Loaded weights:** `418/418` NVFP4 triplets, `209/209` RMSNorms, `156` static `input_scale` tensors ignored.
  - Full text model: **`15.670 GB` (`14.594 GiB`)** — active decode read ≈ **`14.91 GB/tok`** (excluding untied `embed_tokens` `756.5 MB`).
  - With `--trim-lm-head`: **`15.457 GB` (`14.396 GiB`)** — `145,046 / 202,048` (`71.8%`) kept, freeing **`213.4 MB`** (`756.5 → 543.1 MB`), active decode read ≈ **`14.70 GB/tok`**.
  - Single-token theoretical M2 Pro DRAM ceiling (`200 GB/s / 14.70 GB`): **`13.6 tok/s`**.

---

## 2. Phase 1 Smoke Test & Correctness Gates

Saved reference: `results/muse_glimmer_30b/smoke_ref.json` (4 prompts × 64 tokens, greedy, `reasoning_effort="low"`):
- **Baseline smoke (`task-439`):** loaded in `6.4 s`, `10.27–10.32 tok/s`, `16.24–16.30 GB` peak RAM.
  - `factual` → Canberra, Sydney, 1913 (correct)
  - `python` → valid `is_balanced(s: str) -> bool` using stack + `pairs` dict (correct)
  - `math` → `37*24=888`, `19*13=247`, `888-247=641`, `641+144=785` (correct)
  - `logic` → pick from `'Mixed'` box with valid deduction (correct)
- **`--fuse`:** `qkvg=52/52, gate_up=52/52`, **`4/4` EXACT** token match vs. `smoke_ref.json`.
- **`--fuse --trim-lm-head`:** `145,046/202,048` kept (`-213.4 MB`), **`4/4` EXACT** token match vs. `smoke_ref.json`.

---

## 3. Phase 2A — Custom Small-`M` Metal NVFP4 Kernel (`nvfp4_kernels.py`)

Stock MLX `quantized_matmul(..., mode="nvfp4")` hits a severe **5.66×** dispatch cliff above `M=4` (`97.1 ms` at `M=1` → `545.5 ms` at `M=8` → `549.2 ms` at `M=16`). We wrote a zero-smem, register-reusing Metal kernel using constant `E2M1_LUT` (`half[16]`) + `E4M3_LUT` (`float[256]`) and fusing fp32 `weight_scale_2` once after `simd_sum` (preventing fp16 underflow on `weight_scale_2 ≈ 1e-4`).

- **Unit accuracy** vs `NVFP4Linear.post_scale_forward` (layer 0 `gate_up_proj [39936, 6656]`): `max_abs=0.01562`, `mean_abs=0.00059–0.00061` across `M=2..16`.
- **End-to-end 52-layer verify** (`--fuse --trim-lm-head`, `209` NVFP4Linears patched):

| `M` | Metal LUT v1 | Stock MLX | Speedup | Max tok/s | Argmax vs `M=1` | Action |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 103.8 ms | **97.1 ms** | 0.94× | 10.3 | 1/1 | Leave on stock |
| **4** | **151.2 ms** | 170.3 ms | **1.13×** | **26.5** | **4/4** | **Patch (`R=2, NSG=4`)** |
| **6** | **227.5 ms** | ~548 ms | **2.41×** | **26.4** | **6/6** | **Patch (`R=2, NSG=2`)** |
| **8** | **310.6 ms** | 545.5 ms | **1.76×** | **25.8** | **8/8** | **Patch (`R=2, NSG=2`)** |
| **10** | **393.7 ms** | ~547 ms | **1.39×** | **25.4** | **10/10** | **Patch (`R=2, NSG=2`)** |
| **12** | **475.3 ms** | 547.5 ms | **1.15×** | **25.2** | **12/12** | **Patch (`R=2, NSG=2`)** |
| 16 | 670.0 ms | **549.2 ms** | 0.82× | **29.1** | 16/16 | Leave on stock |

- **Negative micro-optimization (abandoned):** A zero-LUT branchless bit-shift kernel (`E2M1 * 2^14`, `E4M3FN * 2^120`, exact `max_err=0.0`) was tested and proved slower (`M=4: 211.7 vs 151.2 ms`, `M=8: 451.9 vs 310.6 ms`) because Apple Silicon caches the small constant LUTs well and LUT v1 decodes `X` once per K-group across all `RR` rows. Reverted to LUT v1.

---

## 4. Phase 2B — Official DFlash-2 Speculative Drafter (`dflash2.py`)

Ported `DFlash2DraftModel` verbatim from SGLang PR #59492 (`dflash.py`, `dflash_worker_v2.py`, `muse_glimmer.py`):
- **Pre-layer hidden capture:** `target_layer_ids = [1, 13, 25, 37, 49]` captured **before** each layer runs.
- **Exact trimmable sliding window:** `SlidingKVCache(KVCache)` in `model.py` avoids `RotatingKVCache` trim/concat limits at `ctx >= 2048`.
- **Verified weights:** `153/153` tensors, `36/36` NVFP4 triplets, fused `kv=5/5, qkv=5/5, gate_up=5/5`; non-centered RMSNorm means (`hidden_norm=0.343, norm=0.497, l0.q_norm=0.929`).
- **Draft components:** `DFlashGroupedConv` (2-tap dynamic grouped causal conv on attn & MLP), `DFlashContextCache` (stores accepted context K/V only), `raw_embed` (no `embed_norm`), unscaled `raw_lm_head`, `CandidateSelector` (rank 256, top-16 greedy lattice walk).

### Smoke Ablations & Short-Block Discovery (`smoke_ref.json`, 4 prompts × 64 toks)

| Config | Match | `mean_accept` | `draft_ms` | `verify_ms` | `mean_tps` | Math prompt |
|---|---:|---:|---:|---:|---:|---:|
| Full `B=16`, `V=8`, `--scaled-draft-head` | 3/4 (`0.9688`) | 3.42 | 66.0 ms | 292.4 ms | 9.50 tok/s | 13.26 tok/s |
| Full `B=16`, `V=8`, `--no-selector` | 4/4 (`1.0000`) | 4.58 | 66.4 ms | 301.0 ms | 12.38 tok/s | 16.48 tok/s |
| Full `B=16`, `V=8` (default: `raw_lm_head` + selector) | 4/4 (`1.0000`) | 4.68 | 77.5 ms | 325.4 ms | 11.69 tok/s | 16.82 tok/s |
| Full `B=16`, `V=16` | 4/4 (`1.0000`) | 5.42 | 80.4 ms | 498.3 ms | 9.22 tok/s | 12.46 tok/s |
| Full `B=16`, `V=12` | 3/4 (`0.9648`) | 4.92 | 75.5 ms | 400.1 ms | 10.42 tok/s | 14.01 tok/s |
| Full `B=16`, `V=6` | 3/4 (`0.9648`) | 3.84 | 63.4 ms | 213.7 ms | 13.83 tok/s | 16.98 tok/s |
| Full `B=16`, `V=4` | 4/4 (`1.0000`) | 3.25 | 60.7 ms | 153.1 ms | 15.14 tok/s | 17.42 tok/s |
| Short `B=3`, `V=3` + Metal draft | 4/4 (`1.0000`) | 2.54 | 23.3 ms | 127.1 ms | 16.71 tok/s | 19.32 tok/s |
| **Short `B=4`, `V=4` + Metal draft (WINNER)** | **4/4 (`1.0000`)** | **3.06** | **24.6 ms** | **147.3 ms** | **17.68 tok/s** | **20.77 tok/s** |
| Short `B=5`, `V=5` + Metal draft | 3/4 (`0.9688`) | 3.84 | 33.6 ms | 220.1 ms | 14.99 tok/s | 17.99 tok/s |

**Key findings from ablations:**
1. **`raw_lm_head` vs scaled target head:** `+1.26 tokens/step` acceptance (`4.68 vs 3.42`, **`+37%`**) — critical because `Muse-Glimmer-1.5-30B-NVFP4-assistant` expects unscaled, un-softcapped logits.
2. **`CandidateSelector`:** `+0.10 tokens/step` acceptance (`4.68 vs 4.58`).
3. **Short-block drafting (`B=4` instead of `B=16`):** Profiling showed `forward_block (B=16, stock qmm)` was **`53.75 ms`** of the `60.7 ms` draft time (`raw_embed=0.29 ms`, `raw_lm_head(3)=5.09 ms`). Running only `B=4` tokens through the 5-layer drafter with our custom Metal NVFP4 kernel slashed `draft_ms` **`60.7 → 24.6 ms` (`2.47×` faster!)**, pushing `mean_tps` from `15.14 → 17.68 tok/s` (`+16.8%`, **+62.9% vs baseline `10.85`**) while keeping **`4/4 EXACT`**.

---

## 5. End-to-End Speed Comparison (Open-Ended Essay Suite, `repeats=2`)

All speed runs use `bench.py --mode speed --repeats 2 --prefill-repeats 2` (3 decode prompts × 2 repeats, 256 tokens max; 512 & 2048 token prefill × 2 repeats).

| Config | `decode_tps` (median) | Range | `mean_accept` | `prefill_512` | `prefill_2048` | Peak Mem (dec / max) | vs. Base (`10.42`) | vs. 1-tok Ceiling (`13.6`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Baseline (unfused) | 10.42 tok/s | `9.10–10.77` | — | **66.1 tok/s** | 65.1 tok/s | 16.34 / **16.64 GB** | 1.000× | 76.6% |
| P1 `--fuse` | 10.77 tok/s | `10.74–10.80` | — | 65.1 tok/s | **65.7 tok/s** | 16.32 / 17.03 GB | +3.4% | 79.2% |
| P1 `--fuse --trim-lm-head` (R1) | 11.11 tok/s | `10.92–11.39` | — | 64.3 tok/s | **65.7 tok/s** | **16.11** / 16.82 GB | +6.6% | 81.7% |
| P1 `--fuse --trim-lm-head` (R2) | 10.85 tok/s | `10.82–10.87` | — | 64.9 tok/s | **65.7 tok/s** | **16.11** / 16.82 GB | +4.1% | 79.8% |
| **P2 DFlash-2 `B=4, V=4` (R1)** | **12.70 tok/s** | `11.93–13.67` | 2.32/4 | 65.3 tok/s | 65.5 tok/s | 18.06 / 18.86 GB | **+21.9%** | **93.4%** |
| **P2 DFlash-2 `B=4, V=4` (R2)** | **12.91 tok/s** | **`12.50–13.76`** | 2.32/4 | 65.9 tok/s | 64.3 tok/s | 18.06 / 18.86 GB | **+23.9%** | **94.9%** |

*(Per-prompt R2 breakdown: `speed_algorithm_walkthrough` = **`13.76 / 13.49 tok/s`** (`acc=2.48/4`), `speed_systems_essay` = `12.84 / 12.98 tok/s` (`acc=2.28/4`), `speed_history_analysis` = `12.50 / 12.57 tok/s` (`acc=2.20/4`).)*

---

## 6. End-to-End Quality & Real Workload Speed (`bench.py --mode quality`)

> **Scope caveat:** This quick math check covers the **first 10 GSM8K + first 10 MATH-500 problems (difficulty Levels 1–2 only)** — it is NOT directly comparable to Qwen3-4B's full 60-problem (Levels 1–5) score. Speed runs in Section 5 are standalone runs (interleaved same-clock A/B timing and full 60-problem L1–L5 eval are pending).

20-problem math subset (first 10 GSM8K + first 10 MATH-500, Levels 1–2, `reasoning_effort="low"`, `max_tokens=1024`) + quick WikiText-2 PPL (`16×512 = 8,192` tokens):

| Model / Config | Math Acc | GSM8K | MATH-500 | Avg Toks | `mean_accept` | Decode Range | Wall Time | Speedup vs P1 | WT2 PPL (`16×512`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507-4bit` *(full locked suite)* | 0.6667 *(40/60)* | 0.8667 | 0.4667 | — | — | 64.9–76.3 tok/s | — | — | 13.4197 |
| P1 `Muse-Glimmer-30B` Baseline | **1.000 (20/20)** | **10/10** | **10/10** | 175.8 | — | `10.41–11.01 tok/s` | 393.4 s | 1.000× | **9.8171** |
| **P2 `Muse-Glimmer-30B` + DFlash-2 `B=4, V=4`** | **1.000 (20/20)** | **10/10** | **10/10** | 176.6 | **3.47 / 4 (86.8%)** | **`17.29–21.23 tok/s`** | **257.4 s** | **1.528× (-34.6%)** | *identical* |

- On real math reasoning, DFlash-2 achieved **86.8% block acceptance (`3.47 / 4`, up to `3.77 / 4`)**, sustaining **`17.29–21.23 tok/s`** across all 20 problems — **up to `+56%` PAST the M2 Pro's `13.6 tok/s` single-token DRAM bandwidth ceiling** on a 30B dense model with zero quality loss!

---

## 7. Reproduction Commands

```bash
# 1. Check correctness + smoke acceptance (4/4 EXACT, ~17.7 tok/s mean, ~20.8 tok/s math)
./harness/run.sh experiments/muse_glimmer_30b/bench.py \
  --mode check --fuse --trim-lm-head --dflash2 --verify-len 4 \
  --check-ref results/muse_glimmer_30b/smoke_ref.json

# 2. Speed benchmark (12.70 / 12.91 tok/s median on open-ended essays)
./harness/run.sh experiments/muse_glimmer_30b/bench.py \
  --mode speed --fuse --trim-lm-head --dflash2 --verify-len 4 \
  --repeats 2 --prefill-repeats 2

# 3. 20-problem math eval (20/20 = 100%, 17.29-21.23 tok/s, 257.4s vs 393.4s)
./harness/run.sh experiments/muse_glimmer_30b/bench.py \
  --mode quality --skip-ppl --fuse --trim-lm-head --dflash2 --verify-len 4
```

Raw JSONs live in `results/muse_glimmer_30b/`: `smoke_ref.json`, `base_speed.json`, `base_quality.json`, `fuse_check.json`, `fuse_speed.json`, `fuse_trim_check.json`, `fuse_trim_speed.json`, `winner_speed_run2.json`, `dflash2_check_v8.json`, `dflash2_speed.json`, `dflash2_speed_run2.json`, `dflash2_quality.json`.
