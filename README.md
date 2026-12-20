# mac-llm-limits

How far can hardware-constrained LLMs be pushed on an **Apple M2 Pro (32 GB, ~200 GB/s unified memory bandwidth)**?
Agent-driven, speedrun-style research: a locked harness, one metric per track, interleaved same-clock A/B runs to control laptop thermal drift, and a strict keep/revert experiment loop. See `AGENTS.md` for the research rules.

---

## Results Summary (M2 Pro, 32 GB)

> **Reporting convention:** Because M2 Pro clocks drift thermally across long sessions (`68.28 → 64.60 tok/s` observed on stock decode), headline speedups lead with **interleaved same-clock A/B runs (mean ± pstdev)** rather than ratios against a baseline run taken hours earlier. Standalone 2-run harness medians are listed alongside.

### Track A — `mlx-community/Qwen3-4B-Instruct-2507-4bit` (Locked Harness, `results/results.tsv`)

| Track / Experiment | Status | Primary Metric | Interleaved Gain (same-clock) | Standalone Harness Result | Correctness & Caveats |
|---|---|---|---:|---|---|
| **Baseline** (`results/BASELINE.md`) | Locked | `decode_tps` / `math_acc` | — | `64.88 / 65.88 tok/s`; prefill-2048 `458.3 / 469.6`; peak `2.522 / 3.297 GB`; math `0.6667` (`40/60`: GSM8K `26/30`, MATH-500 `14/30`); MMLU-Pro `0.4500` (`90/200`); WT2 PPL `13.4197` | Locked reference at commit `517ed26` |
| **#2 EAGLE-3 Adaptive** + Metal `qmv_seq_a2_half` (`experiments/eagle3/`, `results/TRACK2_EAGLE3.md`) | **KEPT** | `decode_tps` | **`+12.91% ± 0.11%`** (`67.11 → 75.78 tok/s`, 3 rounds: `+13.07 / +12.85 / +12.82%`) | `75.24 / 76.25 tok/s`; prefill-2048 `403.2 / 403.3 tok/s` (`-12%`); peak `2.652 / 4.058 GB`; math wall time `272.8 s` vs `364.2 s` (`1.335×`) | **`10/12` greedy** (2 BF16 `T>1` ties, margin `0.000 / 0.250`, vs stock MLX `T>1` `9/12`); prompt-only logit check is `0.0` (generated-token `t>0` logit audit pending); math `40/60` with **GSM8K `26→27` / MATH-500 `14→13` swap** |
| **#3 Adaptive `B=1→4` Parallel Sampling + DeepConf** + Metal `qmv_multi_b4` (`experiments/parallel_voting/`) | **KEPT** | `math_acc` | — (`1.46×` faster `B=4` e2e vs stock MLX) | **`0.7333 ± 0.0167`** 2-seed mean (`45/60` s42, `43/60` s123, **+6.7 pp** vs `40/60`); GSM8K `29/30` on both seeds; `11.99 / 11.95 s` (`1.98×` baseline latency) | Small 60-problem set (2-seed variance = 2 problems); `majority == deepconf == tail_conf` (`close_top2 ≈ 0`); gain comes mostly from recovering `max_tokens=512` truncations (`22/60` escalated) |
| **#5 Vocab / LM-Head Script Trimming** (`experiments/vocab_trim/`) | **KEPT** | `decode_tps` | **`+2.46% ± 0.35%`** (3 rounds: `+2.85 / +2.53 / +2.01%`) | `66.26 / 66.28 tok/s` (`+0.61%` vs baseline R2 `65.88`); `+1 MB` RAM (`2.523 / 3.298 GB`) | **English/Latin/Greek/ASCII scope only**; `12/12` greedy, `4/4` top-1, `math=0.6667`, `know=0.4500`, WT2 PPL `13.42 → 13.82` (`19` CJK tokens / `32,768`; evaluated `--report-only`) |
| **#1 TEAL Activation Sparsity** (`results/TRACK1_TEAL_NEGATIVE.md`) | Reverted | `decode_tps` | — | `68.93 tok/s` (`b35`) / `73.85 tok/s` (`b55`) | Custom Metal kernels hit `2.16–2.82×` on `down_proj`, but 4B 4-bit lacked training-free sparsity headroom (MMLU-Pro `-10 to -16 pp`, WT2 PPL `+1.5 to +6.3`) |

### Track B — `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + Official DFlash-2 (`experiments/muse_glimmer_30b/`)

Isolated from the locked Qwen3-4B `harness/` and `results/results.tsv`. Raw JSON outputs and `smoke_ref.json` are checked into [`results/muse_glimmer_30b/`](results/muse_glimmer_30b/). Native zero-copy ModelOpt NVFP4 engine in MLX with custom small-`M` Metal kernels and a port of the official `1.87 GB` DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).

| Stage | Open-Ended Essay Decode *(standalone)* | Math Subset Decode (20 probs, L1–L2) | Math Subset Acc | Math Wall Time | Peak RAM (dec / max) |
|---|---:|---:|---:|---:|---:|
| P1 Baseline (native NVFP4) | `10.42 tok/s` (`std=0.54`) | `10.41–11.01 tok/s` | `20/20` *(subset)* | `393.4 s` | `16.34 / 16.64 GB` |
| P1 `--fuse` (`qkvg` + `gate_up`, `52/52`) | `10.77 tok/s` (`std=0.02`, `+3.4%`) | — | *4/4 exact* | — | `16.32 / 17.03 GB` |
| P1 `--fuse --trim-lm-head` (`-213.4 MB`) | `11.11 / 10.85 tok/s` (`+6.6% / +4.1%`) | — | *4/4 exact* | — | **`16.11` / `16.82 GB`** |
| **P2 + Short-Block DFlash-2 (`B=4, V=4`) + Metal NVFP4** | **`12.70 / 12.91 tok/s`** (`+21.9% / +23.9%`) | **`17.29–21.23 tok/s`** (`86.8%` accept) | `20/20` *(subset)* | **`257.4 s` (`1.53×`)** | `18.06 / 18.86 GB` |

- **Caveats / pending verification:** The `20/20` math check covers only the **first 10 GSM8K + first 10 MATH-500 problems (difficulty Levels 1–2 only)**, and speed figures above are standalone runs. Full 60-problem (L1–L5) eval, interleaved same-clock A/B timing, and `results.tsv` logging are queued next.
- Custom small-`M` Metal NVFP4 kernel beats stock MLX's dispatch cliff by **`1.13–2.41×`** (`M=4..12`, `100%` argmax match).
- Reaches **`~80–82%`** of the M2 Pro's 200 GB/s DRAM bus in single-token decode and **up to `+56%` past** the `13.6 tok/s` single-token ceiling on the math subset (`9.8171` WikiText-2 PPL on `16×512`).
- Includes `serving_engine.py` (`MuseGlimmerNVFP4Backend`) with warm prefix caching and multi-turn KV prefix reuse across both target and draft caches.

---

## Setup & Reproduction

```sh
# 1. Install pinned dependencies
python3 -m pip install -r requirements.txt

# 2. Download optional draft / 30B weights (not included in git)
./harness/run.sh experiments/eagle3/download.py                  # Track #2 EAGLE-3 draft (~417 MB)
./harness/run.sh experiments/muse_glimmer_30b/download.py        # Muse-Glimmer-30B text shards (15.7 GB)
./harness/run.sh experiments/muse_glimmer_30b/download.py --assistant  # DFlash-2 assistant (1.87 GB)

# 3. Pure-Python CPU tests (no GPU / MLX required)
python3 -m unittest discover -s tests -v

# 4. Local UI harness (http://127.0.0.1:8765)
./harness/run.sh ui/server.py --host 127.0.0.1 --port 8765

# 5. Locked Qwen3-4B benchmarks
./harness/run.sh harness/bench_speed.py --runner experiments/eagle3/runner.py:create_runner
./harness/run.sh harness/eval_quality.py --tasks math --runner experiments/parallel_voting/runner.py:build_runner \
  --runner-args '{"mode": "adaptive", "stage2_batch": 4, "temp": 0.80, "top_p": 0.95, "conf_threshold": -0.15, "vote": "deepconf", "quorum": 2, "use_metal_b4": true, "seed": 42}'

# 6. Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 benchmarks
./harness/run.sh experiments/muse_glimmer_30b/bench.py --mode check --fuse --trim-lm-head --dflash2 --verify-len 4 --check-ref results/muse_glimmer_30b/smoke_ref.json
./harness/run.sh experiments/muse_glimmer_30b/bench.py --mode speed --fuse --trim-lm-head --dflash2 --verify-len 4 --repeats 2 --prefill-repeats 2
./harness/run.sh experiments/muse_glimmer_30b/bench.py --mode quality --skip-ppl --fuse --trim-lm-head --dflash2 --verify-len 4
```

---

## Plan & Track Status

| # | Idea | Expected gain | Effort | Status |
|---|---|---|---|---|
| 1 | Activation sparsity (TEAL-style): skip weight reads for near-zero activations, custom Metal kernel | 1.3-1.8x decode | Custom kernel | Reverted (negative quality) |
| 2 | EAGLE-style trained draft head for speculative decoding | 1.5-2.5x decode | Moderate | **Kept (`+12.91%` interleaved / `1.335×` math)** |
| 3 | Nearly free parallel sampling + voting/self-verification (bandwidth-bound => batch is cheap) | Accuracy gain at ~same latency | Low | **Kept (`+6.7 pp` 2-seed math / `+10 pp` GSM8K)** |
| 4 | 3-bit quantization + LoRA/QAT recovery | ~25% faster/smaller, near 4-bit quality | Moderate | Planned |
| 5 | Vocab / LM-head trimming | ~5-15% decode (estimate) | Low | **Kept (`+2.46%` interleaved, Latin scope)** |
| - | Long shot: draft on Neural Engine (Core ML) while GPU verifies | Unknown, novel | High | Planned |

Notes: #1 and #2/#3 interfere (batched verification lowers sparsity). #4 and #5 stack cleanly with everything.

## Layout
```
harness/                      locked Qwen3-4B eval + benchmark code (do not edit)
experiments/
  eagle3/                     Track #2 EAGLE-3 + Metal qmv_seq_a2_half + download.py
  parallel_voting/            Track #3 adaptive B=1->4 + DeepConf + Metal qmv_multi_b4
  vocab_trim/                 Track #5 script-trimmed LM head
  muse_glimmer_30b/           Native MLX NVFP4 + DFlash-2 engine, Metal kernel, serving backend
tests/                        pure-Python CPU unit tests (zero MLX/GPU dependency)
ui/                           zero-dependency local dashboard (server.py, index.html)
results/                      results.tsv (append-only), BASELINE.md, write-ups, muse_glimmer_30b/ JSONs
requirements.txt              pinned Python package versions
LICENSE                       MIT License (repo code; external weights remain Apache 2.0)
```
