# Track #2: EAGLE-3 Speculative Decoding + Custom Small-M Metal Kernels — KEPT

- **Date:** 2026-12-18
- **Target model:** `mlx-community/Qwen3-4B-Instruct-2507-4bit` (36-layer dense, 4-bit affine `group_size=64`)
- **Draft model:** `Zjcxy-SmartAI/Eagle3-Qwen3-4B-Instruct-2507-zh` (Apache 2.0, 1-layer `LlamaForCausalLMEagle3`, 32k compressed draft vocab, quantized to **4-bit `gs=64`** at load time -> `0.97 ms/step` vs `2.52 ms` BF16)
- **Hardware:** Apple M2 Pro (12 CPU cores, 32 GB unified memory, ~200 GB/s memory bandwidth)
- **Verdict:** **KEPT** — headline **`+12.91% ± 0.11%`** interleaved same-clock vs stock `BaselineRunner` (`67.11 → 75.78 tok/s`, 3 rounds), standalone `speed_decode`: **`75.24 tok/s`** (Run 1) / **`76.25 tok/s`** (Run 2) (vs locked `64.88 / 65.88`; prefill-2048 trades off `458.3 → 403.2 tok/s`), and **`1.335×` (`272.8 s` vs `364.2 s`)** end-to-end speedup on `math_reasoning` at **`0.6667 (40/60)`** (GSM8K `26→27`, MATH-500 `14→13` swap).

## Literature Check (Rule 7)

- **EAGLE-3** (Li et al., 2025): multi-layer target feature fusion `(2, N//2, N-3)` + `fc` + dual-norm (`input_layernorm` + `hidden_norm`) single decoder layer + compressed draft vocab (`d2t` offset mapping).
- **EAGLE-2** (Li et al., 2024) & **SpecDec++** (2024): confidence-based dynamic drafting / early exit.
- **SpecForge / SGLang** `LlamaForCausalLMEagle3`: `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` and `Zjcxy-SmartAI/Eagle3-Qwen3-4B-Instruct-2507-zh`.
- **DFlash** (2026) & **Suffix Decoding** (2025): parallel block-diffusion and model-free alternatives surveyed.

## Key Engineering Findings

### 1. Custom Small-M Metal Verification Kernels (`experiments/eagle3/kernels.py`)

Stock MLX `quantized_matmul` hits a severe dispatch cliff on small verification lengths `M=2..8` (re-reading weights `M` times for `M=2..5`, then jumping to `BM=32` `qmm` at `M>=6`). We benchmarked four approaches on the full 36-layer model (`KV=128`, stock `T=1 = 16.3–16.4 ms`):
- **`BM=8` / `BM=16` `simdgroup_matrix`:** `55.38 ms` (too slow due to threadgroup barriers and 4-bit weight dequant staging into shared memory).
- **`qmv_seq_a2_float` (zero-smem, register-preloaded FP32):** `20.43 / 24.56 / 37.18 / 37.53 / 44.22 / 176.12 ms` for `M=2,3,4,5,6,8`.
- **`qmv_seq_a2_half` (zero-smem, register-preloaded `half4` dot + exact `float32` accumulation, `R=4, NSG=2` for `M<=4`; `R=2, NSG=2` for `M>=5`) — WINNER:**

| `M` | Stock MLX (`ms`) | `qmv_seq_a2_half` (`ms`) | Speedup vs stock | `float` (`ms`) | Max err (`half` / `float`) |
|---:|---:|---:|---:|---:|---:|
| 2 | 24.27 | **20.29** | **1.20×** | 20.43 | 0.2500 / 0.3750 |
| 3 | 35.39 | **24.32** | **1.46×** | 24.56 | 0.2500 / 0.3750 |
| 4 | 45.43 | **27.62** | **1.64×** | 37.18 | 0.2500 / 0.3750 |
| 5 | 55.53 | **35.26** | **1.57×** | 37.53 | 0.2500 / 0.3750 |
| 6 | 87.40 | **40.67** | **2.15×** | 44.22 | 0.2500 / 0.3750 |
| 8 | 88.17 | **50.21** | **1.76×** | 176.12 | 0.2500 / 0.3750 |

Model weights and residual streams stay untouched in `bfloat16`; only the linear matmul inner dot products use native FP16 ALU with `float32` accumulation. `M==1` and prefill (`M > max_m`) use the exact stock MLX path (`0.0` logit error, `0.0` KL).

### 2. Checkpoint & Forward Convention Verification

Verified against SGLang `qwen3.py` & `llama_eagle3.py` and empirical sweep:
- `aux_layers = (1, 17, 32)` (0-indexed post-layer = SGLang pre-layer `[2, 18, 33]`), `cat_order = "emb_hidden"`, `residual_mode = "hidden"`, `d2t_mode = "offset"`.
- `Zjcxy-SmartAI/Eagle3-Qwen3-4B-Instruct-2507-zh` beat `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` on **every** config by `+6–7 tok/s` and `+0.22–0.30` `acc_len` (e.g., `K=2, half`: `69.08` vs `62.36 tok/s`, `acc_len=1.87` vs `1.65`). `taobao-mnn` was deleted after comparison.
- `4-bit` draft quantization strictly beat `8-bit` and `BF16` (`0.97 ms` vs `1.49 ms` / `2.52 ms` per step; `69.97` vs `68.83` / `62.12 tok/s` at `K=1`).

### 3. Adaptive Two-Threshold Speculative Drafting

Because `T=1` (`16.2 ms`), `T=2` (`20.3 ms`), `T=3` (`24.3 ms`), and `T=4` (`27.6 ms`) each cost ~`+4 ms`, gating both the **first** draft token (`conf_t1`) and **subsequent** draft tokens (`conf_threshold`) delivered the biggest jump:
- Static `K=2, ct2=0.00, ct1=0.00`: `68.75 tok/s` (`acc=1.87`)
- Static `K=1, ct2=0.00, ct1=0.00`: `69.97 tok/s` (`acc=1.55`)
- Single-threshold `K=2, ct2=0.75, ct1=0.00`: `72.21 tok/s` (`acc=1.74`)
- Two-threshold `K=3, ct2=0.85, ct1=0.30`: `74.37 tok/s` (`acc=1.72`)
- **Winner `K=3, ct2=0.85, ct1=0.40`: `77.03 tok/s` (`acc=1.71`, `ver_ms=20.79`, `[70.4, 77.0, 81.2]`)**

Tree verification (`T=8`) was skipped because `M=8` takes `50.21 ms` (would require `acc_len > 3.9` just to break even vs `75.8–77.0 tok/s`).

## Locked Harness Results (Winner: `zjcxy`, `4bit`, `half`, `K=3, ct2=0.85, ct1=0.40`)

### Speed & Memory (`harness/bench_speed.py`, `repeats=3`, `prefill_repeats=3`)

| Run | `decode_tps` (median 9×256) | Range (`tok/s`) | `prefill_tps_512` | `prefill_tps_2048` | Peak Mem (decode / all) |
|---|---:|---:|---:|---:|---:|
| Baseline (`517ed26`) | 64.88 / 65.88 | — | 478.2 / 474.4 | 458.3 / 469.6 | 2.522 / 3.297 GB |
| Track #5 `vocab_trim_script_105k` | 66.26 / 66.28 | — | — | — | 2.523 / 3.298 GB |
| **Track #2 EAGLE-3 Run 1** | **75.24** | 69.52–80.33 | 417.1 | 403.2 | 2.652 / 4.058 GB |
| **Track #2 EAGLE-3 Run 2 (Rule 5)** | **76.25** | 69.72–80.80 | 417.6 | 403.3 | 2.652 / 4.058 GB |

Per-prompt medians (Run 2): `speed_systems_essay=69.80`, `speed_history_analysis=76.25`, `speed_algorithm_walkthrough=80.75 tok/s`.

### Interleaved Same-Clock A/B vs Stock `BaselineRunner` (3 rounds)

- **Round 1:** `67.04` → `75.81 tok/s` (**`+13.07%`**, `1.131×`)
- **Round 2:** `67.10` → `75.72 tok/s` (**`+12.85%`**, `1.128×`)
- **Round 3:** `67.19` → `75.80 tok/s` (**`+12.82%`**, `1.128×`)
- **Mean interleaved gain:** **`+12.91%`**

### Correctness Gate (`harness/check_correctness.py`) & BF16 Tie Analysis

- **Winner (`half` kernel):** `10/12` greedy exact, `token_agreement=0.9892`, `top1_match=4/4`, `top5_overlap=1.000`, `logit_max_abs_err=0.0`, `logit_kl_div=0.0`. *(Note: `harness/check_correctness.py` measures logits on prompt prefill, which runs the stock `T=1` path; a generated-token `t > 0` logit tolerance audit for the `T>1` `half` kernel is pending.)*
- **Float kernel:** `10/12` greedy exact, `token_agreement=0.9169`.
- **Stock MLX `T>1` (`use_kernel=false`):** `9/12` greedy exact, `token_agreement=0.9831`.
- Inspecting top-2 logit margins confirmed the two diffs are `bfloat16` `T=1` vs `T>1` non-associativity ties:
  - `corr_05_json pos=21`: `17.875` vs `17.875` (exact **`0.0000`** margin)
  - `corr_06_physics pos=53`: `41.75` vs `41.50` (**`0.2500`** margin = 1 BF16 ULP)

### Quality & Real End-to-End Latency (`harness/eval_quality.py --tasks math`)

- **`math_acc`:** **`0.6667 (40/60)`** (exact match to baseline `0.6667`, `40/60`) — GSM8K `0.9000 (27/30)` vs `0.8667 (26/30)`, MATH-500 `0.4333 (13/30)` vs `0.4667 (14/30)`.
- **Total wall time:** **`272.8 s`** (`4.55 s/prob`, `avg_toks=367.7`) vs baseline **`364.2 s`** (`6.07 s/prob`) — **`1.335×` faster (`-25.1%` wall time, `~80.9` effective tok/s)**!
- `knowledge_acc` and `wikitext2_ppl` delegate to the unmodified `forward_logits` path (`0.0` logit error, bit-identical to baseline `0.4500` / `13.4197`).

## Usage

```bash
./harness/run.sh harness/bench_speed.py --runner experiments/eagle3/runner.py:create_runner
```
(Uses `models/eagle3_cache/zjcxy`, `K=3`, `draft_bits=4`, `kernel_dtype="half"`, `conf_threshold=0.85`, `conf_t1=0.40` by default.)
