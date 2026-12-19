# Track #3 — Parallel Sampling + Voting / Self-Verification (`experiments/parallel_voting/`)

**Status: KEPT** (`mode="adaptive"`, `stage2_batch=4`, Metal `qmv_multi_b4`, `temp=0.80`, `top_p=0.95`, `conf_threshold=-0.15`, `vote="deepconf"`, `quorum=2`).

## 1. Literature Check (Rule 7)
- **Self-Consistency (Wang et al., 2022):** Sample diverse chain-of-thought paths and aggregate final answers via majority vote.
- **DeepConf (Meta AI / UCSD, ICLR 2026):** Weight candidate traces by token-level confidence (`exp(mean_logprob)`) and filter low-confidence/incomplete traces.
- **CISC (Google Research, 2025):** Confidence-Informed Self-Consistency weighting answers by internal model probability.
- **CASE (EMNLP 2026):** Confidence-aware adaptive early stopping / escalation — solve easy problems at `B=1` and escalate uncertain problems to parallel sampling.
- **CGES (2025):** Consensus-guided early stopping once a quorum of finished trajectories agree.

## 2. M2 Pro Batched-Decode Roofline & Custom Metal Kernel (`kernels.py`)
Stock MLX `quantized_matmul` hits a sharp dispatch cliff at small batch sizes:
- `B=1`: `14.61 ms` (`1.00×`)
- `B=2`: `22.39 ms` (`1.53×`)
- `B=4`: `42.36 ms` (`2.90×` — dispatches `qmv` 4× instead of reusing weights)
- `B=8`: `84.59 ms` (`5.50×` — switches to `BM=32` `qmm`)
- `B=16 / 32`: `90.58 / 92.7 ms` (`5.89× / 6.03×`, ~345 total tok/s)

Our register-reusing custom Metal kernel **`qmv_multi`** (`B=4, R=2`, 128-bit `uint4` vectorized `X` loads, `R=2` output rows per simdgroup, 2 simdgroups = 64 threads/threadgroup) reads each 4-bit weight **once** across all `B` trajectories:
- Full-model `B=4` decode step: **`42.36 ms → 28.67 ms`** (**`1.48×` faster than stock MLX, only `1.96×` of `B=1`**).
- End-to-end 5-problem `B=4` math sanity check: **`65.80 s` (`13.16 s/prob`)** vs stock **`96.00 s` (`19.20 s/prob`)** (**`1.46×` real end-to-end speedup**).
- Dispatches **only** when `x.ndim == 3 and x.shape[1] == 1 and x.shape[0] in (2, 4)`, leaving `B=1` and prefill (`L > 1`) **100% bit-identical** to stock MLX.

## 3. Full Ablation Table (`harness/eval_quality.py --tasks math`, locked 60 problems)

Zero prompt changes: uses the exact locked user prompt & chat template (`system_prompt=None`, `max_tokens=512`).

| Experiment | Mode / Config | Seed | `math_acc` | GSM8K | MATH-500 | Avg Lat | Total Sec |vs Baseline Lat | Escalated | Early-Stop |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`B=1` greedy) | `BaselineRunner` | — | **0.6667** (40/60) | 26/30 (86.7%) | 14/30 (46.7%) | 6.07 s | 364.2 s | 1.00× | — | — |
| Exp A | Fixed `B=4`, `qmv_multi_b4`, `T=0.75`, `q=3` | 42 | **0.7500** (45/60) | **29/30 (96.7%)** | **16/30 (53.3%)** | 12.16 s | 730.0 s | 2.00× | 0/60 (fixed) | 19 |
| **Exp B (WINNER)** | **Adaptive `B=1→4`, `qmv_multi_b4`, `T=0.80`, `q=2`** | **42** | **0.7500 (45/60)** | **29/30 (96.7%)** | **16/30 (53.3%)** | **11.99 s** | **719.4 s** | **1.98×** | **22/60** | 2 |
| **Exp B (Rule 5 confirm)** | **Adaptive `B=1→4`, `qmv_multi_b4`, `T=0.80`, `q=2`** | **123** | **0.7167 (43/60)** | **29/30 (96.7%)** | **14/30 (46.7%)** | **11.95 s** | **717.1 s** | **1.97×** | **22/60** | 2 |
| Exp C | Adaptive `B=1→16`, stock `qmm`, `T=0.80`, `q=3` | 42 | **0.7500** (45/60) | **29/30 (96.7%)** | **16/30 (53.3%)** | 24.52 s | 1472.4 s | 4.04× | 22/60 | 5 |

### Offline Voting & Oracle Ablation (from cached JSONL logs)

| Run | `slot0_boxed` | `majority` | `deepconf` | `tail_conf` | Oracle (any boxed) | `close_top2` |
|---|---:|---:|---:|---:|---:|---:|
| Exp A (`s42`) | 36/60 | 45/60 | 45/60 | 45/60 | 46/60 | 0 |
| Exp B (`s42`) | 39/60 | 45/60 | 45/60 | 45/60 | 45/60 | 0 |
| Exp B (`s123`) | 39/60 | 43/60 | 43/60 | 43/60 | 43/60 | 1 |
| Exp C (`s42`) | 39/60 | 45/60 | 45/60 | 45/60 | 45/60 | 0 |

### MATH-500 Difficulty Breakdown (L1–L5, 6 problems per level)

| Run | GSM8K | L1 | L2 | L3 | L4 | L5 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`B=1`) | 26/30 | 5/6 | 5/6 | 4/6 | 0/6 | 0/6 | 40/60 |
| Exp A (`B=4`, `s42`) | **29/30** | **6/6** | 5/6 | 4/6 | 0/6 | 1/6 | **45/60** |
| Exp B (`B=1→4`, `s42`) | **29/30** | **6/6** | 5/6 | 4/6 | 0/6 | 1/6 | **45/60** |
| Exp B (`B=1→4`, `s123`) | **29/30** | **6/6** | 5/6 | 3/6 | 0/6 | 0/6 | **43/60** |
| Exp C (`B=1→16`, `s42`) | **29/30** | 5/6 | 5/6 | 4/6 | 0/6 | **2/6** | **45/60** |

## 4. Key Insights
1. **Almost zero wrong `\boxed{}` answers:** Across all three `seed=42` runs, whenever *any* trajectory finished with `\boxed{}`, filtered voting picked the right answer **45/46 times (97.8%)** on Exp A and **45/45 (100%)** on Exp B & Exp C.
2. **`close_top2` ≈ 0:** Because distinct wrong `\boxed{}` answers almost never compete, `majority == deepconf == tail_conf` on every single run, and `self_verify` tie-breaking is unnecessary.
3. **Why adaptive `B=1→4` wins:** It accepts **38/60 (63.3%)** easy problems at Stage 1 (`avg 4.78 s/prob`) and only escalates the **22/60** truncated problems (`avg 24.45 s/prob`, **100%** were `s1_done=False`). That gives the same `0.7500` peak as `B=1→16` in **half the wall time** (`719.4 s` vs `1472.4 s`).
4. **Two-seed confirmation (Rule 5):**
   - `seed=42`: **`0.7500` (45/60, +8.33 pp)**, `719.4 s`
   - `seed=123`: **`0.7167` (43/60, +5.00 pp)**, `717.1 s`
   - **2-seed mean:** **`0.7333` (44.0/60, +6.67 pp)**, with GSM8K locked at **29/30 (96.7%, +10.0 pp)** on *both* seeds.
5. **Remaining ceiling:** MATH-500 L4 stayed `0/6` even with `B=16` because Qwen3-4B hits the locked `max_tokens=512` CoT budget before emitting `\boxed{}`.

## 5. Correctness Gate (`harness/check_correctness.py`)
PASS with winning runner args (`mode="adaptive", stage2_batch=4, use_metal_b4=true`):
- `greedy_exact_matches`: **12/12** (`token_agreement = 1.0000`)
- `top1_match`: **4/4**, `top5_overlap = 1.000`
- `logit_max_abs_err`: **0.0**, `logit_kl_div`: **0.0**

## 6. Reproduction Commands

```bash
# Correctness gate
./harness/run.sh harness/check_correctness.py \
  --runner experiments/parallel_voting/runner.py:build_runner \
  --runner-args '{"mode": "adaptive", "stage2_batch": 4, "temp": 0.80, "top_p": 0.95, "conf_threshold": -0.15, "vote": "deepconf", "quorum": 2, "use_metal_b4": true, "seed": 42}'

# Winning math evaluation (seed=42; swap seed=123 to confirm)
./harness/run.sh harness/eval_quality.py \
  --tasks math \
  --runner experiments/parallel_voting/runner.py:build_runner \
  --runner-args '{"mode": "adaptive", "stage2_batch": 4, "temp": 0.80, "top_p": 0.95, "conf_threshold": -0.15, "vote": "deepconf", "quorum": 2, "use_metal_b4": true, "seed": 42}'
```
