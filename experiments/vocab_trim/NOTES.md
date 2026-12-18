# Track #5 — Vocab / LM-Head Trimming (`experiments/vocab_trim/`)

**Status: KEPT** (`mode="script_trim"`, `105,187 / 151,936` in-place row-permuted `embed_tokens`).

## 1. Literature Check (Rule 7)
- **VocabTrim (2025):** Training-free LM-head vocabulary restriction for speculative decoding drafters, reducing memory-bound logit projection latency with minimal acceptance loss.
- **SlimSpec (2026):** Low-rank / SVD factorization of the draft LM head to shrink bytes read per token while keeping exact target verification.
- **vocabtrimmer / multilingual dead-token pruning (2024–2025):** Permanently dropping unused scripts from multilingual vocabularies (e.g., Qwen's 151,936-token vocab) to cut VRAM and LM-head latency on single/target-language deployments.
- **Massive Activations in LLMs (Sun et al., 2024):** Pre-LM-head hidden states lie in a strongly anisotropic subspace dominated by outlier channels — motivating our comparison of activation-covariance PCA (`H-PCA`) and calibrated channel RMS (`H_rms`) screeners against unweighted weight SVD.

## 2. Qwen3-4B-Instruct-2507-4bit LM-Head Profile & Vocab Layout
- Tied `model.embed_tokens` (4-bit affine, `group_size=64`, `151,936 × 2560`): **218.8 MB** (**9.67%** of 2.2629 GB total weights).
- Standalone `embed_tokens.as_linear(h)` (`batch=1`): **1.35–1.57 ms/tok** (~9–10% of the 15.4 ms baseline decode step).
- Contiguous BPE layout:
  - `0..~98,304`: primarily `cl100k_base` (ASCII/Latin/code/math: 96,030 / 98,304 = 97.7%).
  - `~98,304..151,642`: CJK and additional multilingual tokens (including European/Spanish tokens such as `143047 = ' llegó'`).
  - `151,643..151,935`: 293 special tokens (`eos_token_ids = {151643, 151645}`).
- Tokenizer-intrinsic Unicode script filter (`ASCII + Latin + Greek + Punctuation/Symbols/Spaces/Numbers/Control + Special 151643..151935`):
  - **105,187 / 151,936 kept (69.2%)** — drops 46,749 CJK/non-Latin tokens.
  - **151.5 MB** active LM-head slice (saves **67.3 MB/token** read on every decode step).
  - Keeps **100% of input embeddings** intact via in-place row permutation + 0.6 MB `orig_to_row` lookup (zero BPE tokenization penalty, **0 MB extra weight RAM**).
- Disjoint calibration (`calibrate.py`, WikiText-2 *train* rows `0..99` + generic code/math/multilingual prose, 3,584 tokens, cached in `models/vocab_trim_cache/qwen3_4b_cal.npz`):
  - `H-PCA` cumulative energy: r=64 `92.2%`, r=128 `94.2%`, r=256 `96.2%`, r=384 `97.3%`, r=512 `98.1%`.
  - `H_rms` stats: min `0.047`, median `1.533`, p90 `2.266`, max **`125.673`** (**82× outlier ratio**).

## 3. Methodological Note: M2 Pro Thermal Drift
Across the session, stock `BaselineRunner` decode throughput drifted with laptop thermals across separate subprocess runs: `68.28 → 66.14 → 64.60 → 64.85 tok/s` (locked baseline recorded `64.88 / 65.88 tok/s`).
To separate real speedup from clock drift, we report **both**:
1. Locked 2-run `harness/bench_speed.py` confirmation (3 prompts × 3 repeats each), AND
2. **3-round interleaved same-process / same-clock** `generate_timed` comparisons against stock `BaselineRunner`.

## 4. Full Ablation Table

| Config | Greedy | Top-1 | Top-5 | KL Div | Sweep `decode_tps` | Interleaved vs Stock | Decode Mem | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Locked Baseline (`BaselineRunner`) | 12/12 | 4/4 | 1.000 | 0 | 64.88 / 65.88 | — | 2.522 GB | Reference |
| `control` (custom async loop) | 12/12 | 4/4 | 1.000 | 8.93e-5 | 61.94 (1-rep)* | 0% (67.93 vs 67.84) | 2.522 GB | Confirms loop overhead = 0%; 1-ULP bf16 gemm vs gemv (`max_abs=0.125`) |
| `static_98k` (`prefix_k=98304`) | 11/12 | 4/4 | 0.950 | 1.69e-4 | 67.96 (1-rep) | **+3.01%** (+1.95) | 2.522 GB | Misses `143047` (`' llegó'`) in `corr_11_translate`; WT2 chunk-0 PPL `9.413` vs `9.425` |
| `static_65k` (`prefix_k=65536`) | 1/12 | 3/4 | 0.850 | 15.83 | 68.47 (1-rep) | — | 2.522 GB | Too aggressive |
| `hpca_r256_4b_m128_ap` | 0/12 | 3/4 | 0.850 | 5.68 | 68.35 (1-rep) | — | 2.545 GB | Unsorted `argpartition` + screener misses |
| `hpca_r384_4b_m128_ap` | 5/12 | 3/4 | 0.850 | 5.38 | 66.59 (1-rep) | — | 2.557 GB | — |
| `hpca_r384_4b_m128_bm` | 1/12 | 3/4 | 0.850 | 5.38 | 63.88 (1-rep) | — | 2.557 GB | `blockmax` drops co-located frequent BPE tokens |
| `hpca_r512_4b_m128_ap` | 6/12 | 4/4 | 0.900 | 7.41e-4 | 52.43 (1-rep) | — | 2.568 GB | Projection + 4-bit screener too big |
| `hrms_d768_4b_m128_ap` | 6/12 | 4/4 | 0.900 | 1.65e-4 | 60.53 (1-rep) | — | 2.587 GB | Unsorted; 4-bit screener 65.6 MB |
| `hrms_d1024_2b_m128_ap` (unsorted) | 7/12 | 4/4 | 0.950 | 1.57e-4 | 70.69 (1-rep) | — | 2.566 GB | 3 diffs were exact `0.000` bf16 ties! |
| `hrms_d1024_2b_gs128_m256_sort` | 11/12 | 4/4 | 0.950 | 1.49e-4 | 70.44 (1-rep) | — | 2.566 GB | `mx.sort(top_idx)` fixed all 3 ties; misses `40030` |
| `hrms_d1280_2b_gs128_m256_sort` | 12/12 | 4/4 | 0.950 | 1.07e-4 | 68.45 (1-rep) | — | 2.577 GB | 54.7 MB screener |
| `hrms_d1280_2b_gs64_m256_sort` | 12/12 | 4/4 | 0.950 | 9.91e-5 | 68.64 (1-rep) | — | 2.583 GB | 60.8 MB screener |
| `hrms_d1280_2b_gs64_m128_sort` | **12/12** | **4/4** | 0.950 | 1.08e-4 | 68.67 / 68.62 | **+1.12%** (+0.72) | 2.583 GB | Overhead of `argpartition+sort+gather` leaves only ~0.09 ms LM-head gain; teacher-forced WT2 PPL = **24.30**; math `0.6667`, know `0.4500` |
| `hybrid_98k_hpca_r384_4b_m128_bm` | 1/12 | 3/4 | 0.850 | 5.38 | 72.19 (1-rep) | — | 2.545 GB | Unsorted + `blockmax` |
| **`script_trim` (`105,187 / 151,936`, KEPT)** | **12/12** | **4/4** | 0.950 | **1.65e-4** | **66.26 / 66.28** | **+2.46%** (+1.60) | **2.523 GB** | **0 MB extra weight RAM; exact math/know; 0% overhead** |

*\*Transient thermal/background dip on the 1-repeat sweep; same-process interleaved test confirmed `control` = `67.90, 67.96` vs stock `68.28, 67.40`.*

### Why `two_stage_hrms` Lost to `script_trim`
1. **Kernel/launch overhead:** Standalone interleaved LM-head+argmax microbenchmark measured `full = 1.39–1.52 ms` vs `hrms_d1280_2b_sort = 1.32 ms` (only **~0.08–0.10 ms** saved, because `argpartition + sort + gather + qmm` cancels most of the 2-bit bandwidth savings). By contrast, `script_trim` is a **single** `quantized_matmul + argmax` (`1.05–1.11 ms`, **~0.36–0.44 ms** saved).
2. **Teacher-forced tail quality:** Half-channel 2-bit screening only puts `434/511` (`84.9%`) of WikiText-2 ground-truth surprise tokens in `top_m=128`, inflating full WT2 PPL from `13.42` to **`24.30`**.
3. **Memory:** `script_trim` permutes `embed_tokens` **in-place** (`+0.001 GB` decode memory vs `+0.061 GB` for `hrms_d1280_2b`).

### Key Engineering Finding: Exact `0.000` bf16 Tie-Breaking
On `hrms_d1024_2b` (unsorted), 3 of 4 greedy mismatches (`corr_03_python` pos 26, `corr_06_physics` pos 53, `corr_07_summary` pos 60) were exact `0.000` bfloat16 ties broken by ascending token ID in full-vocab `argmax`. Sorting `top_idx = mx.sort(top_idx)` fixed all 3 ties cleanly (and coalesced row gathers).

## 5. Confirmed Winner Results: `script_trim` (`105,187 / 151,936`)

- **Speed (`harness/bench_speed.py`, 3 prompts × 3 repeats):**
  - Run 1: **`decode_tps = 66.26 tok/s`** (`std=0.16`, range `65.99–66.46`), `prefill_tps_512 = 464.9`, `prefill_tps_2048 = 456.9`
  - Run 2: **`decode_tps = 66.28 tok/s`** (`std=0.11`, range `66.10–66.42`, **0.03% delta**), `prefill_tps_512 = 464.9`, `prefill_tps_2048 = 457.0`
  - Locked baseline comparison: Run 1 `+2.13%` (vs `64.88`), Run 2 `+0.61%` (vs `65.88`)
- **Interleaved same-clock check vs stock (`generate_timed`, 256 tok):**
  - Round 1: `stock = 64.69` → `script_trim = 66.53` (`+1.84`, **`+2.85%`**)
  - Round 2: `stock = 64.66` → `script_trim = 66.30` (`+1.64`, **`+2.53%`**)
  - Round 3: `stock = 64.83` → `script_trim = 66.13` (`+1.31`, **`+2.01%`**)
  - Mean: **`+2.46%` (+1.60 tok/s)** — matches theoretical `0.36 ms / 15.4 ms ≈ 2.3%` saving.
- **Memory:** `peak_memory_gb_decode = 2.523 GB` (+0.001 GB vs `2.522`), `peak_memory_gb = 3.298 GB` (+0.001 GB vs `3.297`).
- **Correctness (`harness/check_correctness.py --report-only`):**
  - `greedy_exact_matches`: **12/12** (`token_agreement = 1.0000`)
  - `top1_match`: **4/4**, `top5_overlap = 0.950`, `logit_kl_div = 1.650e-4` (6× below `1e-3` tol)
  - Note: `logit_max_abs_err = 65.25` only on dropped CJK/non-Latin columns clamped to `floor_val = min_kept - 20.0`.
- **Quality (`harness/eval_quality.py`):**
  - `math_acc`: **0.6667 (40/60)** — GSM8K **0.8667 (26/30)**, MATH-500 **0.4667 (14/30)**, `avg_toks = 373.9` (exact match to baseline!)
  - `knowledge_acc`: **0.4500 (90/200)** (exact match to baseline at every checkpoint!)
  - `wikitext2_ppl`: **13.8165** (`avg_nll = 2.6259`, `+0.397` vs baseline `13.4197`). Root cause verified: **exactly 19 CJK proper-noun tokens out of 32,768 (0.058%)** in Wikipedia articles (e.g., `'聖'`, `'甫'`, `'衛'`, `'八'`, `'處'`, `'士'`, `'史'`) were clamped to `floor_val`, adding ~`+0.029` avg NLL. On the remaining 99.94% of tokens, PPL is lossless.
- **Stackability:** Pure in-place row permutation + prefix slice on `embed_tokens` composes cleanly with Tracks #1 (TEAL), #2 (EAGLE), #3 (parallel sampling + voting), and #4 (3-bit quantization).

## 6. Note on Runner Bug Fixed During Track #5
In `VocabTrimRunner.generate_timed`, reading `detokenizer.last_segment` inside `if detokenizer.last_segment: text_parts.append(detokenizer.last_segment)` consumed the streaming buffer on the condition check, leaving `res.text == ""`. Fixed by storing `seg = detokenizer.last_segment` before checking/appending.

## 7. Reproduction Commands

```bash
# Correctness check
./harness/run.sh harness/check_correctness.py \
  --runner experiments/vocab_trim/runner.py:build_runner \
  --runner-args '{"mode": "script_trim"}' \
  --report-only

# Speed benchmark
./harness/run.sh harness/bench_speed.py \
  --runner experiments/vocab_trim/runner.py:build_runner \
  --runner-args '{"mode": "script_trim"}'

# Quality evaluation
./harness/run.sh harness/eval_quality.py \
  --runner experiments/vocab_trim/runner.py:build_runner \
  --runner-args '{"mode": "script_trim"}'

# Full ablation sweep (optional; builds cached screeners under models/vocab_trim_cache/)
./harness/run.sh experiments/vocab_trim/calibrate.py
./harness/run.sh experiments/vocab_trim/sweep.py
```
