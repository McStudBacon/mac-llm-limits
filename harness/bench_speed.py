"""Locked speed & memory benchmark for mac-llm-limits.

Measures strictly serially:
1. Warmup (64 prompt tokens -> 32 gen tokens, discarded)
2. Decode suite: 3 natural long-form prompts, max_tokens=256, stop_on_eos=True, repeats=3
3. Prefill scaling suite: exact 512 and 2048 prompt tokens, max_tokens=64, stop_on_eos=False, repeats=3
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    DECODE_MAX_TOKENS,
    DECODE_REPEATS,
    DEFAULT_MODEL,
    PREFILL_GEN_TOKENS,
    PREFILL_LENGTHS,
    PREFILL_REPEATS,
    SPEED_PROMPTS_PATH,
    WARMUP_MAX_TOKENS,
    WARMUP_PROMPT_TOKENS,
)
from runner import load_runner


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.mean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def run_bench_speed(
    runner,
    repeats: int = DECODE_REPEATS,
    prefill_repeats: int = PREFILL_REPEATS,
) -> Dict[str, Any]:
    rows = _load_jsonl(SPEED_PROMPTS_PATH)
    decode_prompts = [r for r in rows if r.get("kind") == "decode"]
    prefill_sources = [r for r in rows if r.get("kind") == "prefill_source"]
    if len(decode_prompts) != 3 or not prefill_sources:
        raise RuntimeError(
            f"Expected 3 decode prompts and 1 prefill_source in {SPEED_PROMPTS_PATH}"
        )

    source_tokens = runner.encode(prefill_sources[0]["text"], add_special_tokens=False)
    max_needed = max(PREFILL_LENGTHS)
    if len(source_tokens) < max_needed:
        raise RuntimeError(
            f"prefill_source only tokenized to {len(source_tokens)} tokens; need >= {max_needed}"
        )

    # 1. Warmup (discarded)
    print(f"Warmup: {WARMUP_PROMPT_TOKENS} prompt -> {WARMUP_MAX_TOKENS} gen tokens...")
    warmup_res = runner.generate_timed(
        source_tokens[:WARMUP_PROMPT_TOKENS],
        max_tokens=WARMUP_MAX_TOKENS,
        stop_on_eos=False,
    )
    print(f"  warmup done ({warmup_res.decode_tps:.1f} tok/s, {warmup_res.peak_memory_gb:.2f} GB)")

    # 2. Natural decode suite
    print(f"\nDecode suite: {len(decode_prompts)} prompts x {repeats} repeats (max_tokens={DECODE_MAX_TOKENS})")
    decode_trials: List[Dict[str, Any]] = []
    for p in decode_prompts:
        formatted = runner.format_chat(p["prompt"])
        ptoks = runner.encode(formatted, add_special_tokens=False)
        for rep in range(repeats):
            res = runner.generate_timed(ptoks, max_tokens=DECODE_MAX_TOKENS, stop_on_eos=True)
            trial = {
                "prompt_id": p["id"],
                "repeat": rep + 1,
                "prompt_tokens": res.prompt_tokens,
                "gen_tokens": res.gen_tokens,
                "prefill_tps": res.prefill_tps,
                "decode_tps": res.decode_tps,
                "prefill_sec": res.prefill_sec,
                "decode_sec": res.decode_sec,
                "peak_memory_gb": res.peak_memory_gb,
                "finish_reason": res.finish_reason,
            }
            decode_trials.append(trial)
            print(
                f"  [{p['id']} #{rep + 1}] prompt={res.prompt_tokens} gen={res.gen_tokens} "
                f"decode={res.decode_tps:.2f} tok/s prefill={res.prefill_tps:.1f} tok/s "
                f"mem={res.peak_memory_gb:.2f} GB ({res.finish_reason})"
            )

    decode_tps_stats = _stats([t["decode_tps"] for t in decode_trials])
    decode_prefill_stats = _stats([t["prefill_tps"] for t in decode_trials])
    decode_mem_stats = _stats([t["peak_memory_gb"] for t in decode_trials])
    short_runs = [t for t in decode_trials if t["gen_tokens"] < DECODE_MAX_TOKENS]

    # 3. Prefill scaling suite
    prefill_results: Dict[str, Any] = {}
    all_peak_mems = [t["peak_memory_gb"] for t in decode_trials]
    for plen in PREFILL_LENGTHS:
        print(f"\nPrefill suite: exact {plen} tokens -> {PREFILL_GEN_TOKENS} gen tokens x {prefill_repeats} repeats")
        ptoks = source_tokens[:plen]
        trials: List[Dict[str, Any]] = []
        for rep in range(prefill_repeats):
            res = runner.generate_timed(ptoks, max_tokens=PREFILL_GEN_TOKENS, stop_on_eos=False)
            trial = {
                "repeat": rep + 1,
                "prompt_tokens": res.prompt_tokens,
                "gen_tokens": res.gen_tokens,
                "prefill_tps": res.prefill_tps,
                "decode_tps": res.decode_tps,
                "prefill_sec": res.prefill_sec,
                "decode_sec": res.decode_sec,
                "peak_memory_gb": res.peak_memory_gb,
                "finish_reason": res.finish_reason,
            }
            trials.append(trial)
            all_peak_mems.append(res.peak_memory_gb)
            print(
                f"  [len={plen} #{rep + 1}] prompt={res.prompt_tokens} gen={res.gen_tokens} "
                f"prefill={res.prefill_tps:.1f} tok/s decode={res.decode_tps:.2f} tok/s "
                f"mem={res.peak_memory_gb:.2f} GB ({res.finish_reason})"
            )
        prefill_results[str(plen)] = {
            "prefill_tps": _stats([t["prefill_tps"] for t in trials]),
            "decode_tps": _stats([t["decode_tps"] for t in trials]),
            "peak_memory_gb": _stats([t["peak_memory_gb"] for t in trials]),
            "trials": trials,
        }

    summary = {
        "decode_tps": decode_tps_stats["median"],
        "prefill_tps_512": prefill_results["512"]["prefill_tps"]["median"],
        "prefill_tps_2048": prefill_results["2048"]["prefill_tps"]["median"],
        "decode_tps_512": prefill_results["512"]["decode_tps"]["median"],
        "decode_tps_2048": prefill_results["2048"]["decode_tps"]["median"],
        "peak_memory_gb": float(max(all_peak_mems)),
        "peak_memory_gb_decode": decode_mem_stats["max"],
        "peak_memory_gb_512": prefill_results["512"]["peak_memory_gb"]["max"],
        "peak_memory_gb_2048": prefill_results["2048"]["peak_memory_gb"]["max"],
        "decode_short_runs": len(short_runs),
    }

    print("\n=== Speed Summary ===")
    print(f"  decode_tps (median 9x256): {summary['decode_tps']:.2f} tok/s (std={decode_tps_stats['std']:.2f}, range={decode_tps_stats['min']:.2f}-{decode_tps_stats['max']:.2f})")
    print(f"  prefill_tps_512:           {summary['prefill_tps_512']:.1f} tok/s")
    print(f"  prefill_tps_2048:          {summary['prefill_tps_2048']:.1f} tok/s")
    print(f"  peak_memory_gb_decode:     {summary['peak_memory_gb_decode']:.3f} GB")
    print(f"  peak_memory_gb (max all):  {summary['peak_memory_gb']:.3f} GB")
    if short_runs:
        print(f"  WARNING: {len(short_runs)} decode run(s) stopped before {DECODE_MAX_TOKENS} tokens!")

    return {
        "model": runner.model_id,
        "adapter": runner.adapter_path,
        "draft_model": runner.draft_model_id,
        "summary": summary,
        "decode_suite": {
            "decode_tps": decode_tps_stats,
            "prefill_tps": decode_prefill_stats,
            "peak_memory_gb": decode_mem_stats,
            "trials": decode_trials,
        },
        "prefill_suite": prefill_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked speed & memory benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--runner", default=None, help="module_or_path.py:factory_name")
    parser.add_argument("--runner-args", default=None, help="JSON dict of kwargs for runner factory")
    parser.add_argument("--repeats", type=int, default=DECODE_REPEATS)
    parser.add_argument("--prefill-repeats", type=int, default=PREFILL_REPEATS)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    runner_args = json.loads(args.runner_args) if args.runner_args else None
    runner = load_runner(
        model_id=args.model,
        adapter_path=args.adapter,
        draft_model_id=args.draft_model,
        runner_spec=args.runner,
        runner_args=runner_args,
    )
    result = run_bench_speed(runner, repeats=args.repeats, prefill_repeats=args.prefill_repeats)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
