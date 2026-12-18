"""Run correctness, speed, and quality suites serially with a single loaded model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bench_speed import run_bench_speed
from check_correctness import run_check_correctness
from config import (
    DECODE_REPEATS,
    DEFAULT_KL_TOL,
    DEFAULT_MAX_ABS_TOL,
    DEFAULT_MODEL,
    PREFILL_REPEATS,
)
from eval_quality import run_eval_quality
from runner import load_runner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full locked harness serially")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--runner", default=None)
    parser.add_argument("--runner-args", default=None)
    parser.add_argument("--tasks", default="math,knowledge,ppl")
    parser.add_argument("--repeats", type=int, default=DECODE_REPEATS)
    parser.add_argument("--prefill-repeats", type=int, default=PREFILL_REPEATS)
    parser.add_argument("--max-abs-tol", type=float, default=DEFAULT_MAX_ABS_TOL)
    parser.add_argument("--kl-tol", type=float, default=DEFAULT_KL_TOL)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--skip-correctness", action="store_true")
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

    combined = {
        "model": runner.model_id,
        "adapter": runner.adapter_path,
        "draft_model": runner.draft_model_id,
        "runner": args.runner,
    }
    exit_code = 0

    if not args.skip_correctness:
        corr = run_check_correctness(
            runner,
            max_abs_tol=args.max_abs_tol,
            kl_tol=args.kl_tol,
            report_only=args.report_only,
        )
        combined["correctness"] = corr
        if not corr["summary"]["passed"] and not args.report_only:
            exit_code = 1

    speed = run_bench_speed(runner, repeats=args.repeats, prefill_repeats=args.prefill_repeats)
    combined["speed"] = speed

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if tasks:
        qual, _ = run_eval_quality(runner, tasks=tasks, save_details=False)
        combined["quality"] = qual

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
