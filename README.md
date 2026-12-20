# mac-llm-limits

How far can hardware-constrained LLMs be pushed on an **Apple M2 Pro (32 GB, ~200 GB/s unified memory bandwidth)**?
Agent-driven, speedrun-style research: a locked harness, one metric per track, interleaved same-clock confirmation runs, and a strict keep/revert experiment loop. See `AGENTS.md` for the research rules.

---

## Results Summary (M2 Pro, 32 GB)

### Track A — `mlx-community/Qwen3-4B-Instruct-2507-4bit` (Locked Harness, `results/results.tsv`)

| Track / Experiment | Status | Primary Metric | Baseline | Result | Gain / Notes |
|---|---|---|---:|---:|---|
| **Baseline** (`results/BASELINE.md`) | Locked | `decode_tps` / `math_acc` | — | `64.88 tok/s` / `0.6667` | R2: `65.88 tok/s`; prefill-2048: `458.3 tok/s`; peak RAM: `2.522 / 3.297 GB`; GSM8K `26/30 (86.7%)`, MATH-500 `14/30 (46.7%)`, MMLU-Pro `90/200 (45.0%)`, WT2 PPL `13.4197` |
| **#2 EAGLE-3 Adaptive** + Metal `qmv_seq_a2_half` (`experiments/eagle3/`, `results/TRACK2_EAGLE3.md`) | **KEPT** | `decode_tps` | `64.88 tok/s` | **`75.24 / 76.25 tok/s`** | **+16.0%** vs locked baseline (**+12.91%** interleaved same-clock); **`1.335×` faster** e2e on 60-problem math eval (`272.8 s` vs `364.2 s`) at identical `40/60` accuracy; `2.652 GB` decode RAM |
| **#3 Adaptive `B=1→4` Parallel Sampling + DeepConf** + Metal `qmv_multi_b4` (`experiments/parallel_voting/`) | **KEPT** | `math_acc` | `0.6667` (`40/60`) | **`0.7500` (s42) / `0.7167` (s123)** | **2-seed mean `0.7333` (+6.7 pp)**; **GSM8K `86.7% → 96.7%` (`29/30`)** on both seeds; `1.98×` baseline latency (`1.46×` faster `B=4` e2e than stock MLX) |
| **#5 Vocab / LM-Head Script Trimming** (`experiments/vocab_trim/`) | **KEPT** | `decode_tps` | `64.88 tok/s` | **`66.26 / 66.28 tok/s`** | **+2.46%** interleaved same-clock; `+1 MB` RAM; `12/12` greedy; exact `math_acc` & `knowledge_acc` (stackable with #2) |
| **#1 TEAL Activation Sparsity** (`results/TRACK1_TEAL_NEGATIVE.md`) | Reverted | `decode_tps` | `64.88 tok/s` | `68.93 / 73.85 tok/s` | Custom Metal kernels hit `2.16–2.82×` on `down_proj`, but 4B 4-bit lacked training-free sparsity headroom (MMLU-Pro `-10 to -16 pp`, WT2 PPL `+1.5 to +6.3`) |

### Track B — `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + Official DFlash-2 (`experiments/muse_glimmer_30b/`)

Isolated from the locked Qwen3-4B `harness/` and `results/results.tsv`. Native zero-copy ModelOpt NVFP4 engine in MLX with custom small-`M` Metal kernels and a port of the official `1.87 GB` DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).

| Stage | Open-Ended Essay Decode | Math Eval Decode (20 probs) | Math Acc | Math Wall Time | Peak RAM (dec / max) |
|---|---:|---:|---:|---:|---:|
| P1 Baseline (native NVFP4) | `10.42 tok/s` | `10.41–11.01 tok/s` | **20/20 (100%)** | `393.4 s` | `16.34 / 16.64 GB` |
| P1 `--fuse` (`qkvg` + `gate_up`, `52/52`) | `10.77 tok/s` *(+3.4%)* | — | *4/4 exact* | — | `16.32 / 17.03 GB` |
| P1 `--fuse --trim-lm-head` (`-213.4 MB`) | `11.11 / 10.85 tok/s` *(+6.6% / +4.1%)* | — | *4/4 exact* | — | **`16.11` / `16.82 GB`** |
| **P2 + Short-Block DFlash-2 (`B=4, V=4`) + Metal NVFP4** | **`12.70 / 12.91 tok/s`** *(+21.9% / +23.9%)* | **`17.29–21.23 tok/s`** *(86.8% accept)* | **20/20 (100%)** | **`257.4 s` (`1.53×` faster)** | `18.06 / 18.86 GB` |

- Custom small-`M` Metal NVFP4 kernel beats stock MLX's dispatch cliff by **`1.13–2.41×`** (`M=4..12`, `100%` argmax match).
- Reaches **`~80–82%`** of the M2 Pro's 200 GB/s DRAM bus in single-token decode and **up to `+56%` past** the `13.6 tok/s` single-token ceiling on math reasoning (`9.8171` WikiText-2 PPL on `16×512`).
- Includes `serving_engine.py` (`MuseGlimmerNVFP4Backend`) with warm prefix caching and multi-turn KV prefix reuse across both target and draft caches.

---

## Quick Start

```sh
# Local UI harness (http://127.0.0.1:8765)
./harness/run.sh ui/server.py --host 127.0.0.1 --port 8765

# Locked Qwen3-4B benchmarks
./harness/run.sh harness/bench_speed.py --runner experiments/eagle3/runner.py:build_runner
./harness/run.sh harness/eval_quality.py --tasks math --runner experiments/parallel_voting/runner.py:build_runner

# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 benchmarks
./harness/run.sh experiments/muse_glimmer_30b/bench.py --mode speed --fuse --trim-lm-head --dflash2 --verify-len 4
./harness/run.sh experiments/muse_glimmer_30b/bench.py --mode quality --skip-ppl --fuse --trim-lm-head --dflash2 --verify-len 4
```

---

## Plan

### 1. Baseline (done)
- Pick a current open ~4B model, 4-bit MLX.
- Build `harness/`: decode tok/s, prefill tok/s, peak memory, and a small fixed quality eval (reasoning/math + general knowledge + perplexity on held-out text).
- Record numbers in `results/BASELINE.md`, then lock `harness/`.

### 2. Candidate gains (ranked by likely payoff x how little they've been explored)

| # | Idea | Expected gain | Effort | Status |
|---|---|---|---|---|
| 1 | Activation sparsity (TEAL-style): skip weight reads for near-zero activations, custom Metal kernel | 1.3-1.8x decode | Custom kernel | Reverted (negative quality) |
| 2 | EAGLE-style trained draft head for speculative decoding | 1.5-2.5x decode | Moderate | **Kept (+16.0% / 1.335× math)** |
| 3 | Nearly free parallel sampling + voting/self-verification (bandwidth-bound => batch is cheap) | Accuracy gain at ~same latency | Low | **Kept (+6.7 pp math / +10 pp GSM8K)** |
| 4 | 3-bit quantization + LoRA/QAT recovery | ~25% faster/smaller, near 4-bit quality | Moderate | Planned |
| 5 | Vocab / LM-head trimming | ~5-15% decode (estimate) | Low | **Kept (+2.46% interleaved)** |
| - | Long shot: draft on Neural Engine (Core ML) while GPU verifies | Unknown, novel | High | Planned |

Notes: #1 and #2/#3 interfere (batched verification lowers sparsity). #4 and #5 stack cleanly with everything.

## Layout
```
harness/                      locked Qwen3-4B eval + benchmark code (do not edit)
experiments/
  eagle3/                     Track #2 EAGLE-3 + Metal qmv_seq_a2_half kernel
  parallel_voting/            Track #3 adaptive B=1->4 + DeepConf + Metal qmv_multi_b4
  vocab_trim/                 Track #5 script-trimmed LM head
  muse_glimmer_30b/           Native MLX NVFP4 + DFlash-2 engine, Metal kernel, serving backend
ui/                           zero-dependency local dashboard (server.py, index.html)
results/                      results.tsv (append-only), BASELINE.md, write-ups
```
