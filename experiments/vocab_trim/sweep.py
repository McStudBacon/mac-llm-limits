"""Serial ablation sweep for Track #5 (Vocab / LM-head trimming).

Runs each candidate through the LOCKED harness scripts in fresh subprocesses
(one GPU job at a time per Rule 6) and prints/saves a summary table.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = str(REPO_ROOT / "harness" / "run.sh")
RUNNER_SPEC = "experiments/vocab_trim/runner.py:build_runner"

CONFIGS: List[Dict[str, Any]] = [
    {"name": "control", "args": {"mode": "control"}},
    {"name": "static_98k", "args": {"mode": "static_prefix", "prefix_k": 98304}},
    {"name": "static_65k", "args": {"mode": "static_prefix", "prefix_k": 65536}},
    {
        "name": "hpca_r256_4b_m128_ap",
        "args": {"mode": "two_stage_hpca", "rank": 256, "bits": 4, "group_size": 64, "top_m": 128, "select": "argpartition", "prefix_k": 0},
    },
    {
        "name": "hpca_r384_4b_m128_ap",
        "args": {"mode": "two_stage_hpca", "rank": 384, "bits": 4, "group_size": 64, "top_m": 128, "select": "argpartition", "prefix_k": 0},
    },
    {
        "name": "hpca_r384_4b_m128_bm",
        "args": {"mode": "two_stage_hpca", "rank": 384, "bits": 4, "group_size": 64, "top_m": 128, "select": "blockmax", "prefix_k": 0},
    },
    {
        "name": "hpca_r512_4b_m128_ap",
        "args": {"mode": "two_stage_hpca", "rank": 512, "bits": 4, "group_size": 64, "top_m": 128, "select": "argpartition", "prefix_k": 0},
    },
    {
        "name": "hrms_d768_4b_m128_ap",
        "args": {"mode": "two_stage_hrms", "d": 768, "bits": 4, "group_size": 64, "top_m": 128, "select": "argpartition", "prefix_k": 0},
    },
    {
        "name": "hrms_d1024_2b_m128_ap",
        "args": {"mode": "two_stage_hrms", "d": 1024, "bits": 2, "group_size": 128, "top_m": 128, "select": "argpartition", "prefix_k": 0},
    },
    {
        "name": "hybrid_98k_hpca_r384_4b_m128_bm",
        "args": {"mode": "two_stage_hpca", "rank": 384, "bits": 4, "group_size": 64, "top_m": 128, "select": "blockmax", "prefix_k": 98304},
    },
]


def run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    out_dir = REPO_ROOT / "models" / "vocab_trim_cache" / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for cfg in CONFIGS:
        name = cfg["name"]
        args_json = json.dumps(cfg["args"])
        print(f"\n==================== {name} ====================")
        corr_out = out_dir / f"{name}_corr.json"
        speed_out = out_dir / f"{name}_speed.json"

        run_cmd([
            RUN_SH, "harness/check_correctness.py",
            "--runner", RUNNER_SPEC,
            "--runner-args", args_json,
            "--report-only",
            "--json-out", str(corr_out),
        ])
        run_cmd([
            RUN_SH, "harness/bench_speed.py",
            "--runner", RUNNER_SPEC,
            "--runner-args", args_json,
            "--repeats", "1",
            "--prefill-repeats", "1",
            "--json-out", str(speed_out),
        ])

        corr = json.loads(corr_out.read_text(encoding="utf-8"))["summary"]
        spd = json.loads(speed_out.read_text(encoding="utf-8"))["summary"]
        row = {
            "name": name,
            "args": cfg["args"],
            "greedy_exact": corr["greedy_exact_matches"],
            "greedy_total": corr["greedy_total"],
            "top1_match": corr["top1_match"],
            "logit_total": corr["logit_total"],
            "top5_overlap": corr["top5_overlap"],
            "logit_max_abs_err": corr["logit_max_abs_err"],
            "logit_kl_div": corr["logit_kl_div"],
            "decode_tps": spd["decode_tps"],
            "prefill_tps_2048": spd["prefill_tps_2048"],
            "peak_memory_gb": spd["peak_memory_gb"],
            "peak_memory_gb_decode": spd["peak_memory_gb_decode"],
        }
        rows.append(row)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n\n=== ABLATION SWEEP SUMMARY ===")
    hdr = f"{'Config':32s} {'Greedy':>7s} {'Top1':>5s} {'Top5':>6s} {'MaxAbs':>9s} {'KL':>10s} {'DecTPS':>8s} {'DecMem':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:32s} "
            f"{r['greedy_exact']:2d}/{r['greedy_total']:2d}   "
            f"{r['top1_match']:1d}/{r['logit_total']:1d}  "
            f"{r['top5_overlap']:6.3f} "
            f"{r['logit_max_abs_err']:9.4g} "
            f"{r['logit_kl_div']:10.4g} "
            f"{r['decode_tps']:8.2f} "
            f"{r['peak_memory_gb_decode']:7.3f}"
        )
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
