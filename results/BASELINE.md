# Baseline — `mac-llm-limits`

> [!IMPORTANT]
> **`harness/` is now LOCKED** at commit `517ed26` (per Rule 1 of `AGENTS.md`).
> Do not modify anything under `harness/` to improve a score. All future experiments
> should plug in via `--runner path/to/module.py:factory_name` (or `--adapter` /
> `--draft-model`).

Recorded: `2026-12-18`

## Hardware & Software

| Component | Value |
|---|---|
| Chip | Apple M2 Pro (`applegpu_g14s`), 12 CPU cores |
| Unified Memory | 34,359,738,368 B (32 GB total; `max_recommended_working_set_size` = 26.80 GB, `max_buffer_length` = 20.10 GB) |
| Memory Bandwidth | ~200 GB/s (nominal) |
| Free Disk (after model download) | 24 GiB available (`df -h .`) |
| Python | 3.14.7 (`/Users/james/.local/share/uv/tools/mlx-lm/bin/python`) |
| `mlx` / `mlx-lm` | `0.32.2` / `0.31.3` |
| `transformers` / `huggingface-hub` | `5.17.0` / `1.32.0` |
| `numpy` / `tqdm` | `2.5.3` / `4.70.1` |

## Target Model

| Property | Value |
|---|---|
| Model ID | `mlx-community/Qwen3-4B-Instruct-2507-4bit` |
| HF Snapshot SHA | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| License | Apache 2.0 |
| Architecture | Dense Transformer (`Qwen3ForCausalLM`), `model_type=qwen3` |
| Layers / Hidden / Intermediate | 36 layers / `hidden_size=2560` / `intermediate_size=9728` |
| Attention | GQA 32 query heads / 8 KV heads, `head_dim=128`, QK-Norm, RoPE `theta=5e6` |
| Vocabulary | `151,936` (tied input/output embeddings) |
| Quantization | 4-bit affine, `group_size=64` |
| Weight File (`model.safetensors`) | 2,263,022,417 bytes (**2.263 GB** / 2.108 GiB) |
| Theoretical Decode Ceiling | `200 GB/s / 2.263 GB` ≈ **88.4 tok/s** |

### Why this model
- **`mlx-community/Qwen3.5-4B-MLX-4bit` (3.06 GB):** hybrid GatedDeltaNet architecture (24/32 layers use `ArraysCache` with `is_trimmable() == False`, breaking standard KV-cache rollback required for EAGLE/speculative decoding) and bundles vision encoder weights.
- **`mlx-community/gemma-4-e4b-it-4bit` (5.18 GB):** 8B total multimodal parameters with per-layer input embeddings and KV-sharing layers.
- **`Phi-4-mini` (3.8B):** substantially weaker on math/reasoning and general knowledge compared to Qwen3-4B-Instruct-2507.
- **`Qwen3-4B-Instruct-2507-4bit` (2.26 GB):** clean, uniform 36-layer dense transformer with no `<think>` tag bloat and strong baseline capability, compatible with all planned tracks (TEAL custom Metal kernels, EAGLE speculative decoding, parallel sampling + voting, 3-bit + LoRA/QAT, LM-head/vocab trimming with 151,936 vocab ≈ 9.6% of weights, and Core ML drafting).

## Speed & Memory Results

Two consecutive serial runs were executed via `./harness/run.sh harness/bench_speed.py` (Rule 5 stability check). All 9 standard decode trials generated the full 256 tokens (`decode_short_runs = 0`).

| Metric | Run 1 | Run 2 | Delta (R2 vs R1) | Notes |
|---|---:|---:|---:|---|
| **`decode_tps`** (median 9×256) | **64.88 tok/s** | **65.88 tok/s** | +1.54% | 73.4% / 74.5% of 88.4 tok/s BW ceiling |
| `decode_tps` std / range | 1.44 (62.36–66.61) | 1.57 (62.91–67.29) | — | 3 prompts × 3 repeats |
| `prefill_tps_512` (median ×3) | 478.2 tok/s | 474.4 tok/s | -0.79% | Exact 512 prompt → 64 gen |
| **`prefill_tps_2048`** (median ×3) | **458.3 tok/s** | **469.6 tok/s** | +2.47% | Exact 2048 prompt → 64 gen |
| `decode_tps_512` (median ×3) | 64.86 tok/s | 65.30 tok/s | +0.68% | After 512-tok prefill |
| `decode_tps_2048` (median ×3) | 56.24 tok/s | 59.02 tok/s | +4.94% | After 2048-tok prefill |
| `peak_memory_gb_decode` (max) | 2.522 GB | 2.522 GB | 0.00% | Standard 256-tok decode suite |
| **`peak_memory_gb`** (max all) | **3.297 GB** | **3.297 GB** | 0.00% | Observed on 2048-tok prefill suite |

## Quality Evaluation Results

Executed via `./harness/run.sh harness/eval_quality.py` (total wall time: 614.1 s).

### Summary

| Track Metric | Value | Detail |
|---|---:|---|
| **`math_acc`** | **0.6667** | 40 / 60 (GSM8K + MATH-500, greedy CoT, `max_tokens=512`) |
| `gsm8k_acc` | 0.8667 | 26 / 30 |
| `math500_acc` | 0.4667 | 14 / 30 (L1: 5/6, L2: 5/6, L3: 4/6, L4: 0/6, L5: 0/6) |
| **`knowledge_acc`** | **0.4500** | 90 / 200 MMLU-Pro 10-choice MCQ (logprob argmax over `A`–`J`) |
| **`wikitext2_ppl`** | **13.4197** | `avg_nll = 2.5967`, WikiText-2 raw test, 64 × 512 = 32,768 tokens (32,704 predicted) |

### Math Timing & Grader Audit
- Average latency: **6.07 s / problem**; average generated tokens: **373.9 tok / problem**; total time: **364.2 s**.
- Manual audit of all 20 incorrect math responses confirmed **0 grader false negatives**: every missed item hit `max_tokens=512` truncation before emitting `\boxed{}` (all 40 finished items were graded accurately).

### MMLU-Pro Per-Category Breakdown (12 sampled categories, 200 total)

Total time: **172.7 s**.

| Category | Accuracy | Correct / Total |
|---|---:|---:|
| biology | 0.6471 | 11 / 17 |
| economics | 0.5294 | 9 / 17 |
| law | 0.5294 | 9 / 17 |
| other | 0.5000 | 8 / 16 |
| philosophy | 0.5000 | 8 / 16 |
| psychology | 0.5000 | 8 / 16 |
| health | 0.4706 | 8 / 17 |
| chemistry | 0.4118 | 7 / 17 |
| math | 0.4118 | 7 / 17 |
| engineering | 0.3529 | 6 / 17 |
| physics | 0.3125 | 5 / 16 |
| business | 0.2353 | 4 / 17 |

*Note:* The 20 strided pages across the 12,032-row sorted MMLU-Pro test split landed in 12 of the 14 categories; the frozen set in `harness/eval_sets/general_knowledge.jsonl` is locked for apples-to-apples comparisons.

### WikiText-2 Perplexity
- Total time: **77.3 s** (`64 × 512 = 32,768` tokens, `32,704` predicted tokens).
- Running perplexity progression: 16 chunks `16.6600`, 32 chunks `12.3924`, 48 chunks `12.6863`, 64 chunks `13.4197`.

## Correctness Gate Reference

Stored in `harness/reference/` (tracked in git):
- `greedy_outputs.json`: 12 diverse prompts, greedy decoding, `max_tokens=64`.
- `ref_logits.npz` (1.13 MB): full-vocab (`151,936`) float32 next-token logits for the first 4 prompts.
- Self-consistency check (`./harness/run.sh harness/check_correctness.py`): **PASS** — `12/12` greedy exact matches, `4/4` top-1 matches, `top5_overlap = 1.000`, `logit_max_abs_err = 0.0` (tol `0.05`), `logit_kl_div = 0.0` (tol `1e-3`).

Tokenizer checks:
- Chat template: `'<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n'` (no `<think>` tags).
- Option letters `A`–`J`: single tokens `[32..41]`.
- `eos_token_ids`: `{151643, 151645}`.

## Reproduction & Plugin Interface

```bash
# Full suite (correctness + speed + quality, single model load)
./harness/run.sh harness/run_all.py --json-out results/run.json

# Individual suites
./harness/run.sh harness/check_correctness.py
./harness/run.sh harness/bench_speed.py --json-out results/speed.json
./harness/run.sh harness/eval_quality.py --json-out results/quality.json

# Custom experiment runner (does not require editing harness/)
./harness/run.sh harness/run_all.py \
  --runner experiments/<exp>/runner.py:build_runner \
  --runner-args '{"param": 1}'
```

The `--runner` factory receives `(model_id, adapter_path, draft_model_id, **runner_args)` and should return an object implementing `BaselineRunner`'s methods (`format_chat`, `encode`, `generate_timed`, `generate_answer`, `forward_logits`, `next_token_logits`, `chunk_nll`).
