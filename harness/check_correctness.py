"""Correctness gate for mac-llm-limits locked harness.

Records or compares:
- Greedy exact-match outputs on all 12 prompts in correctness_prompts.jsonl (max_tokens=64)
- Full-vocab next-token float32 logits on the first 4 prompts (max_abs_err, mean_abs_err, KL, top1, top5)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np

from config import (
    CORRECTNESS_LOGIT_PROMPTS,
    CORRECTNESS_MAX_TOKENS,
    CORRECTNESS_PROMPTS_PATH,
    DEFAULT_KL_TOL,
    DEFAULT_MAX_ABS_TOL,
    DEFAULT_MODEL,
    REF_DIR,
    REF_GREEDY_PATH,
    REF_LOGITS_PATH,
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


def _log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    m = np.max(x64)
    shifted = x64 - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def _kl_div(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    log_p = _log_softmax_f64(ref_logits)
    log_q = _log_softmax_f64(cand_logits)
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(0.0, kl)


def _common_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def record_reference(runner) -> Dict[str, Any]:
    prompts = _load_jsonl(CORRECTNESS_PROMPTS_PATH)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    greedy_records: List[Dict[str, Any]] = []
    logit_arrays: Dict[str, np.ndarray] = {}

    print(f"Recording reference outputs on {len(prompts)} prompts (max_tokens={CORRECTNESS_MAX_TOKENS})...")
    for i, item in enumerate(prompts):
        formatted = runner.format_chat(item["prompt"])
        ptoks = runner.encode(formatted, add_special_tokens=False)
        res = runner.generate_timed(ptoks, max_tokens=CORRECTNESS_MAX_TOKENS, stop_on_eos=True)
        greedy_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "prompt_tokens": ptoks,
                "token_ids": res.token_ids,
                "text": res.text,
                "finish_reason": res.finish_reason,
            }
        )
        print(f"  [{i + 1:2d}/{len(prompts)}] {item['id']:22s} tokens={len(res.token_ids):2d} ({res.finish_reason})")

        if i < CORRECTNESS_LOGIT_PROMPTS:
            logits = np.asarray(runner.next_token_logits(ptoks).astype(mx.float32), dtype=np.float32)
            logit_arrays[item["id"]] = logits

    payload = {
        "model": runner.model_id,
        "max_tokens": CORRECTNESS_MAX_TOKENS,
        "num_prompts": len(greedy_records),
        "num_logit_prompts": len(logit_arrays),
        "outputs": greedy_records,
    }
    REF_GREEDY_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(REF_LOGITS_PATH, **logit_arrays)
    print(f"Saved {REF_GREEDY_PATH}")
    print(f"Saved {REF_LOGITS_PATH} ({REF_LOGITS_PATH.stat().st_size / 1e6:.2f} MB)")
    return {"recorded": True, "num_prompts": len(greedy_records), "num_logit_prompts": len(logit_arrays)}


def run_check_correctness(
    runner,
    max_abs_tol: float = DEFAULT_MAX_ABS_TOL,
    kl_tol: float = DEFAULT_KL_TOL,
    report_only: bool = False,
) -> Dict[str, Any]:
    if not REF_GREEDY_PATH.exists() or not REF_LOGITS_PATH.exists():
        raise FileNotFoundError(
            f"Reference files missing in {REF_DIR}. Run with --record-reference first."
        )

    ref_payload = json.loads(REF_GREEDY_PATH.read_text(encoding="utf-8"))
    ref_outputs = ref_payload["outputs"]
    ref_logits_npz = np.load(REF_LOGITS_PATH)

    greedy_exact = 0
    total_ref_tokens = 0
    total_agree_tokens = 0
    min_prefix = None
    per_prompt: List[Dict[str, Any]] = []

    logit_max_abs_list: List[float] = []
    logit_mean_abs_list: List[float] = []
    logit_kl_list: List[float] = []
    top1_matches = 0
    top5_overlaps: List[float] = []

    print(f"Checking correctness against {REF_GREEDY_PATH.name} and {REF_LOGITS_PATH.name}...")
    for i, ref in enumerate(ref_outputs):
        pid = ref["id"]
        ptoks = ref["prompt_tokens"]
        ref_toks = ref["token_ids"]
        res = runner.generate_timed(ptoks, max_tokens=CORRECTNESS_MAX_TOKENS, stop_on_eos=True)
        cand_toks = res.token_ids

        exact = cand_toks == ref_toks
        if exact:
            greedy_exact += 1

        prefix = _common_prefix_len(ref_toks, cand_toks)
        min_prefix = prefix if min_prefix is None else min(min_prefix, prefix)

        comp_len = max(len(ref_toks), len(cand_toks), 1)
        agree = sum(1 for a, b in zip(ref_toks, cand_toks) if a == b)
        total_agree_tokens += agree
        total_ref_tokens += comp_len

        rec: Dict[str, Any] = {
            "id": pid,
            "exact_match": exact,
            "prefix_match": prefix,
            "ref_len": len(ref_toks),
            "cand_len": len(cand_toks),
        }

        if pid in ref_logits_npz.files:
            ref_l = ref_logits_npz[pid].astype(np.float32)
            cand_l = np.asarray(runner.next_token_logits(ptoks).astype(mx.float32), dtype=np.float32)
            diff = np.abs(ref_l - cand_l)
            max_abs = float(np.max(diff))
            mean_abs = float(np.mean(diff))
            kl = _kl_div(ref_l, cand_l)
            ref_top5 = np.argsort(ref_l)[-5:][::-1]
            cand_top5 = np.argsort(cand_l)[-5:][::-1]
            top1_ok = bool(int(ref_top5[0]) == int(cand_top5[0]))
            top5_ov = len(set(ref_top5.tolist()) & set(cand_top5.tolist())) / 5.0
            if top1_ok:
                top1_matches += 1
            logit_max_abs_list.append(max_abs)
            logit_mean_abs_list.append(mean_abs)
            logit_kl_list.append(kl)
            top5_overlaps.append(top5_ov)
            rec.update(
                {
                    "logit_max_abs_err": max_abs,
                    "logit_mean_abs_err": mean_abs,
                    "logit_kl_div": kl,
                    "top1_match": top1_ok,
                    "top5_overlap": top5_ov,
                }
            )

        per_prompt.append(rec)
        status = "OK" if exact else f"DIFF(prefix={prefix}/{len(ref_toks)})"
        print(f"  [{i + 1:2d}/{len(ref_outputs)}] {pid:22s} {status}")

    n_prompts = len(ref_outputs)
    n_logit = len(logit_max_abs_list)
    logit_max_abs_err = float(max(logit_max_abs_list)) if logit_max_abs_list else 0.0
    logit_mean_abs_err = float(np.mean(logit_mean_abs_list)) if logit_mean_abs_list else 0.0
    logit_kl_div = float(np.mean(logit_kl_list)) if logit_kl_list else 0.0
    top5_overlap = float(np.mean(top5_overlaps)) if top5_overlaps else 0.0
    token_agreement_rate = float(total_agree_tokens / max(total_ref_tokens, 1))

    passed = (
        greedy_exact == n_prompts
        and top1_matches == n_logit
        and logit_max_abs_err <= max_abs_tol
        and logit_kl_div <= kl_tol
    )

    summary = {
        "passed": passed,
        "report_only": report_only,
        "greedy_exact_matches": greedy_exact,
        "greedy_total": n_prompts,
        "token_agreement_rate": token_agreement_rate,
        "min_prefix_match": int(min_prefix or 0),
        "top1_match": top1_matches,
        "logit_total": n_logit,
        "top5_overlap": top5_overlap,
        "logit_max_abs_err": logit_max_abs_err,
        "logit_mean_abs_err": logit_mean_abs_err,
        "logit_kl_div": logit_kl_div,
        "max_abs_tol": max_abs_tol,
        "kl_tol": kl_tol,
    }

    print("\n=== Correctness Summary ===")
    print(f"  greedy_exact_matches: {greedy_exact}/{n_prompts} (token_agreement={token_agreement_rate:.4f}, min_prefix={min_prefix})")
    print(f"  top1_match:           {top1_matches}/{n_logit} (top5_overlap={top5_overlap:.3f})")
    print(f"  logit_max_abs_err:    {logit_max_abs_err:.6g} (tol={max_abs_tol})")
    print(f"  logit_mean_abs_err:   {logit_mean_abs_err:.6g}")
    print(f"  logit_kl_div:         {logit_kl_div:.6g} (tol={kl_tol})")
    print(f"  GATE:                 {'PASS' if passed else ('FAIL (report-only)' if report_only else 'FAIL')}")

    return {
        "model": runner.model_id,
        "adapter": runner.adapter_path,
        "draft_model": runner.draft_model_id,
        "summary": summary,
        "per_prompt": per_prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked correctness gate")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--runner", default=None)
    parser.add_argument("--runner-args", default=None)
    parser.add_argument("--record-reference", action="store_true")
    parser.add_argument("--max-abs-tol", type=float, default=DEFAULT_MAX_ABS_TOL)
    parser.add_argument("--kl-tol", type=float, default=DEFAULT_KL_TOL)
    parser.add_argument("--report-only", action="store_true")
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

    if args.record_reference:
        result = record_reference(runner)
        exit_code = 0
    else:
        result = run_check_correctness(
            runner,
            max_abs_tol=args.max_abs_tol,
            kl_tol=args.kl_tol,
            report_only=args.report_only,
        )
        exit_code = 0 if (result["summary"]["passed"] or args.report_only) else 1

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
