# mac-llm-limits

How far can a ~4B model be pushed on an M2 Pro (32 GB)? Agent-driven, speedrun-style
research: a locked harness, one metric per track, and a keep/revert experiment loop.
See `AGENTS.md` for the rules every agent follows.

## Plan

### 1. Baseline (do first)
- Pick a current open ~4B model, 4-bit MLX.
- Build `harness/`: decode tok/s, prefill tok/s, peak memory, and a small fixed quality
  eval (reasoning/math + general knowledge + perplexity on held-out text).
- Record numbers in `results/BASELINE.md`, then lock `harness/`.

### 2. Candidate gains (ranked by likely payoff x how little they've been explored)

| # | Idea | Expected gain | Effort |
|---|---|---|---|
| 1 | Activation sparsity (TEAL-style): skip weight reads for near-zero activations, custom Metal kernel | 1.3-1.8x decode | Custom kernel |
| 2 | EAGLE-style trained draft head for speculative decoding | 1.5-2.5x decode | Moderate |
| 3 | Nearly free parallel sampling + voting/self-verification (bandwidth-bound => batch is cheap) | Accuracy gain at ~same latency | Low |
| 4 | 3-bit quantization + LoRA/QAT recovery | ~25% faster/smaller, near 4-bit quality | Moderate |
| 5 | Vocab / LM-head trimming | ~5-15% decode (estimate) | Low |
| - | Long shot: draft on Neural Engine (Core ML) while GPU verifies | Unknown, novel | High |

Notes: #1 and #2/#3 interfere (batched verification lowers sparsity). #4 and #5 stack
cleanly with everything.

### 3. Order
1. Baseline + locked harness
2. Quick wins: #5, #3
3. Main tracks: #1 (kernel track) and #2, separately
4. #4, then measure combinations

## Layout
```
harness/     locked eval + benchmark code (do not edit after baseline)
experiments/ one folder per idea
results/     results.tsv (append-only), BASELINE.md, write-ups
```
