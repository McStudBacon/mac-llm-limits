# Project: Pushing the limits of hardware-constrained LLMs on a Mac

This is a research project, not a production model. The goal is to find out how far
a small model can be pushed on this specific machine, measured against a fixed baseline.

## Hardware (fixed)
- Apple M2 Pro, 12 CPU cores, 32 GB unified memory (~21-24 GB usable by the GPU)
- ~200 GB/s memory bandwidth -> decode is bandwidth-bound:
  max tok/s ~= bandwidth / bytes of weights read per token
- ~40 GB free disk: keep at most 2-3 models/datasets on disk; delete after use
- Tools installed: python3 (Homebrew), MLX-LM (`mlx_lm.*`), Ollama

## Research rules (all agents must follow)
1. **Fixed harness.** Everything in `harness/` (data prep, eval, scoring, benchmark
   scripts) is locked once the baseline is recorded. Never edit it to improve a score.
   Changes there need explicit human approval.
2. **One metric per track**, recorded in `results/results.tsv` (append-only):
   `date, track, experiment, git_commit, metric, value, notes`.
3. **Keep/revert loop.** Each experiment is a git commit. Keep it only if it beats the
   current best on the track metric AND passes the correctness check; otherwise revert.
4. **Correctness gate.** Any speed optimization must match reference outputs
   (logits within tolerance, or identical greedy outputs on the fixed prompt set), with
   two explicitly documented exceptions:
   - **BF16 multi-token verify (`T>1`) tie exception:** For speculative decoding where
     `T=1` and `T>1` matmuls differ in floating-point reduction order, any greedy mismatch
     on `harness/check_correctness.py` must be audited on the exact divergence step and
     confirmed to be a near-tie (top-2 logit margin ≤ 1 BF16 ULP), with `0.0` prompt logit
     error / `0.0` KL and token agreement ≥ stock MLX `T>1`, plus a generated-token
     (`t > 0`) logit tolerance audit.
   - **Domain-narrowing optimizations (e.g. script vocab trimming):** Must report exact
     full-vocab perplexity impact alongside greedy/task accuracy, explicitly state the
     supported script/domain scope, and never claim bit-identical full-vocab perplexity.
5. **Re-run winners & prefer interleaved same-clock A/B.** A new record must be confirmed
   by a second run (thermal throttling and noise are real on a laptop chip). Because
   laptop clocks drift across sessions, **interleaved same-clock A/B runs (mean ± std
   across ≥ 3 rounds)** are the primary headline speedup metric, with standalone 2-run
   confirmation reported alongside.
6. **One GPU job at a time.** Agents may plan in parallel, but benchmarks/training run
   serially so measurements are not contaminated.
7. **Literature check first.** Before starting a new idea, search for recent prior work
   (knowledge may be stale) and note it in the experiment's notes.

## Target model
A current open-weight ~4B model, 4-bit quantized in MLX (pick the strongest available
at project start; record the exact model ID and quantization in `results/BASELINE.md`).
