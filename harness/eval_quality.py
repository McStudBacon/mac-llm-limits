"""Locked quality evaluation suite for mac-llm-limits.

Tasks:
- math:      60 problems (30 GSM8K + 30 MATH-500), greedy CoT via runner.generate_answer
- knowledge: 200 MMLU-Pro 10-choice MCQ via single-token next_token_logits argmax
- ppl:       WikiText-2 test held-out perplexity (64 x 512 = 32,768 tokens)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    DEFAULT_MODEL,
    KNOWLEDGE_EVAL_PATH,
    MATH_EVAL_PATH,
    MATH_MAX_TOKENS,
    PPL_EVAL_PATH,
    PPL_NUM_CHUNKS,
    PPL_SEQ_LEN,
)
from runner import load_runner

LETTERS = "ABCDEFGHIJ"
MATH_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final numeric answer inside \\boxed{{}}.\n\n"
    "Problem: {question}"
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_last_boxed(text: str) -> Optional[str]:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    i = idx + len(marker)
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    return "".join(out).strip()


def extract_math_answer(text: str) -> Optional[str]:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    if "####" in text:
        cand = text.split("####")[-1].strip().splitlines()[0].strip()
        if cand:
            return cand
    matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    if matches:
        return matches[-1]
    return None


def _clean_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "").replace("\\$", "")
    s = s.replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("−", "-")
    s = s.strip().rstrip(".")
    # Remove trailing simple units like % or degrees if present inside boxed
    s = s.replace("\\%", "").replace("%", "")
    s = s.strip()
    # Convert \dfrac / \tfrac / \frac{a}{b} (allowing optional sign) to a/b
    frac_m = re.fullmatch(
        r"(-?)\s*\\(?:d|t)?frac\{\s*([^}]+)\s*\}\{\s*([^}]+)\s*\}",
        s,
    )
    if frac_m:
        sign, num, den = frac_m.groups()
        s = f"{sign}({num.strip()})/({den.strip()})"
    # Also handle \frac12 shorthand
    frac_short = re.fullmatch(r"(-?)\s*\\(?:d|t)?frac\s*(-?\d)\s*(\d)", s)
    if frac_short:
        sign, num, den = frac_short.groups()
        s = f"{sign}{num}/{den}"
    # Unwrap simple parentheses around single numbers
    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner.count("(") == inner.count(")"):
            s = inner
        else:
            break
    return s.strip()


def parse_numeric_value(raw: str) -> Tuple[Optional[Fraction], Optional[float]]:
    if raw is None:
        return None, None
    s = _clean_math_str(raw)
    if not s:
        return None, None

    # Handle (num)/(den) from \frac conversion
    paren_frac = re.fullmatch(r"(-?)\(\s*(-?\d+(?:\.\d+)?)\s*\)/\(\s*(-?\d+(?:\.\d+)?)\s*\)", s)
    if paren_frac:
        sign, num_s, den_s = paren_frac.groups()
        try:
            den = Fraction(den_s)
            if den == 0:
                return None, None
            val = Fraction(num_s) / den
            if sign == "-":
                val = -val
            return val, float(val)
        except (ValueError, ZeroDivisionError):
            pass

    # Exact Fraction for integers, decimals, or a/b
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?", s):
        try:
            if "/" in s:
                num_s, den_s = s.split("/", 1)
                den = Fraction(den_s)
                if den == 0:
                    return None, None
                val = Fraction(num_s) / den
            else:
                val = Fraction(s)
            return val, float(val)
        except (ValueError, ZeroDivisionError):
            pass

    # Fallback: extract first plain numeric token if string contains extra words (e.g. "12 apples")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s+[A-Za-z][A-Za-z\s]*", s)
    if m:
        try:
            val = Fraction(m.group(1))
            return val, float(val)
        except ValueError:
            pass

    return None, None


def grade_math(pred_raw: Optional[str], gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    p_frac, p_flt = parse_numeric_value(pred_raw)
    g_frac, g_flt = parse_numeric_value(gold_raw)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac
    if p_flt is not None and g_flt is not None:
        return abs(p_flt - g_flt) <= 1e-6 * max(1.0, abs(g_flt))
    return _clean_math_str(pred_raw).lower() == _clean_math_str(gold_raw).lower()


def eval_math(runner, save_details: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    items = _load_jsonl(MATH_EVAL_PATH)
    print(f"\n[Math] Evaluating {len(items)} problems (max_tokens={MATH_MAX_TOKENS})...")
    t_start = time.perf_counter()

    by_source_correct: Dict[str, int] = defaultdict(int)
    by_source_total: Dict[str, int] = defaultdict(int)
    latencies: List[float] = []
    gen_tokens_list: List[int] = []
    details: List[Dict[str, Any]] = []

    for i, item in enumerate(items):
        prompt = MATH_PROMPT_TEMPLATE.format(question=item["question"])
        ans_res = runner.generate_answer(prompt, max_tokens=MATH_MAX_TOKENS, category=item["source"])
        pred_raw = extract_math_answer(ans_res.text)
        correct = grade_math(pred_raw, item["answer"])

        src = item["source"]
        by_source_total[src] += 1
        if correct:
            by_source_correct[src] += 1
        latencies.append(ans_res.latency_sec)
        gen_tokens_list.append(ans_res.gen_tokens)

        if save_details:
            details.append(
                {
                    "id": item["id"],
                    "source": src,
                    "level": item.get("level", 0),
                    "question": item["question"],
                    "gold": item["answer"],
                    "pred_raw": pred_raw,
                    "correct": correct,
                    "gen_tokens": ans_res.gen_tokens,
                    "latency_sec": ans_res.latency_sec,
                    "response": ans_res.text,
                }
            )

        if (i + 1) % 10 == 0 or (i + 1) == len(items):
            done_c = sum(by_source_correct.values())
            print(f"  [{i + 1:2d}/{len(items)}] running acc={done_c / (i + 1):.3f} ({done_c}/{i + 1})")

    total_sec = time.perf_counter() - t_start
    total = len(items)
    correct_total = sum(by_source_correct.values())
    gsm_acc = by_source_correct["gsm8k"] / max(by_source_total["gsm8k"], 1)
    m500_acc = by_source_correct["math500"] / max(by_source_total["math500"], 1)

    summary = {
        "math_acc": correct_total / max(total, 1),
        "gsm8k_acc": gsm_acc,
        "math500_acc": m500_acc,
        "gsm8k_correct": by_source_correct["gsm8k"],
        "gsm8k_total": by_source_total["gsm8k"],
        "math500_correct": by_source_correct["math500"],
        "math500_total": by_source_total["math500"],
        "math_correct": correct_total,
        "math_total": total,
        "avg_latency_sec": float(np.mean(latencies)) if latencies else 0.0,
        "avg_gen_tokens": float(np.mean(gen_tokens_list)) if gen_tokens_list else 0.0,
        "total_sec": total_sec,
    }
    print(
        f"  MATH RESULT: {summary['math_acc']:.4f} ({correct_total}/{total}) "
        f"| GSM8K={gsm_acc:.4f} ({by_source_correct['gsm8k']}/{by_source_total['gsm8k']}) "
        f"| MATH-500={m500_acc:.4f} ({by_source_correct['math500']}/{by_source_total['math500']}) "
        f"| avg_toks={summary['avg_gen_tokens']:.1f} | {total_sec:.1f}s"
    )
    return summary, details


def _get_option_token_ids(runner) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for ch in LETTERS:
        ids = runner.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"Option letter {ch!r} tokenized to {len(ids)} tokens: {ids}")
        mapping[ch] = ids[0]
    return mapping


def eval_knowledge(runner, save_details: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    items = _load_jsonl(KNOWLEDGE_EVAL_PATH)
    letter_ids = _get_option_token_ids(runner)
    print(f"\n[Knowledge] Evaluating {len(items)} MMLU-Pro MCQ questions (logprob argmax)...")
    t_start = time.perf_counter()

    cat_correct: Dict[str, int] = defaultdict(int)
    cat_total: Dict[str, int] = defaultdict(int)
    details: List[Dict[str, Any]] = []

    for i, item in enumerate(items):
        options = item["options"]
        opt_lines = [f"{LETTERS[j]}. {opt}" for j, opt in enumerate(options)]
        user_msg = (
            f"Question ({item['category']}):\n{item['question']}\n\n"
            + "\n".join(opt_lines)
            + "\n\nRespond with only the single option letter."
        )
        prompt_str = runner.format_chat(user_msg) + "The correct answer is ("
        ptoks = runner.encode(prompt_str, add_special_tokens=False)
        logits = runner.next_token_logits(ptoks)

        valid_letters = LETTERS[: len(options)]
        scores = np.array([float(logits[letter_ids[ch]].item()) for ch in valid_letters], dtype=np.float32)
        pred_idx = int(np.argmax(scores))
        pred_letter = valid_letters[pred_idx]
        correct = pred_letter == item["answer"]

        cat = item["category"]
        cat_total[cat] += 1
        if correct:
            cat_correct[cat] += 1

        if save_details:
            details.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "gold": item["answer"],
                    "pred": pred_letter,
                    "correct": correct,
                }
            )

        if (i + 1) % 50 == 0 or (i + 1) == len(items):
            done_c = sum(cat_correct.values())
            print(f"  [{i + 1:3d}/{len(items)}] running acc={done_c / (i + 1):.3f} ({done_c}/{i + 1})")

    total_sec = time.perf_counter() - t_start
    total = len(items)
    correct_total = sum(cat_correct.values())
    per_category = {
        cat: {
            "acc": cat_correct[cat] / max(cat_total[cat], 1),
            "correct": cat_correct[cat],
            "total": cat_total[cat],
        }
        for cat in sorted(cat_total.keys())
    }

    summary = {
        "knowledge_acc": correct_total / max(total, 1),
        "knowledge_correct": correct_total,
        "knowledge_total": total,
        "per_category": per_category,
        "total_sec": total_sec,
    }
    print(f"  KNOWLEDGE RESULT: {summary['knowledge_acc']:.4f} ({correct_total}/{total}) | {total_sec:.1f}s")
    return summary, details


def eval_ppl(runner) -> Dict[str, Any]:
    rows = _load_jsonl(PPL_EVAL_PATH)
    full_text = "\n\n".join(r["text"] for r in rows)
    tokens = runner.encode(full_text, add_special_tokens=False)
    needed = PPL_SEQ_LEN * PPL_NUM_CHUNKS
    if len(tokens) < needed:
        raise RuntimeError(f"WikiText-2 tokenized to {len(tokens)} tokens; need >= {needed}")

    print(
        f"\n[Perplexity] Evaluating WikiText-2 test: {PPL_NUM_CHUNKS} x {PPL_SEQ_LEN} = {needed} tokens..."
    )
    t_start = time.perf_counter()
    total_nll = 0.0
    total_pred = 0

    for c in range(PPL_NUM_CHUNKS):
        chunk = tokens[c * PPL_SEQ_LEN : (c + 1) * PPL_SEQ_LEN]
        nll, n_pred = runner.chunk_nll(chunk)
        total_nll += nll
        total_pred += n_pred
        if (c + 1) % 16 == 0 or (c + 1) == PPL_NUM_CHUNKS:
            running_ppl = math.exp(total_nll / max(total_pred, 1))
            print(f"  [{c + 1:2d}/{PPL_NUM_CHUNKS}] running ppl={running_ppl:.4f}")

    total_sec = time.perf_counter() - t_start
    avg_nll = total_nll / max(total_pred, 1)
    ppl = math.exp(avg_nll)

    summary = {
        "wikitext2_ppl": ppl,
        "avg_nll": avg_nll,
        "num_chunks": PPL_NUM_CHUNKS,
        "seq_len": PPL_SEQ_LEN,
        "num_tokens": needed,
        "num_predicted_tokens": total_pred,
        "total_sec": total_sec,
    }
    print(f"  PERPLEXITY RESULT: wikitext2_ppl={ppl:.4f} (avg_nll={avg_nll:.4f}) | {total_sec:.1f}s")
    return summary


def run_eval_quality(
    runner,
    tasks: List[str],
    save_details: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    result: Dict[str, Any] = {
        "model": runner.model_id,
        "adapter": runner.adapter_path,
        "draft_model": runner.draft_model_id,
        "tasks": tasks,
        "summary": {},
    }
    details: Dict[str, Any] = {}

    if "math" in tasks:
        math_res, math_det = eval_math(runner, save_details=save_details)
        result["math"] = math_res
        result["summary"]["math_acc"] = math_res["math_acc"]
        result["summary"]["gsm8k_acc"] = math_res["gsm8k_acc"]
        result["summary"]["math500_acc"] = math_res["math500_acc"]
        if save_details:
            details["math"] = math_det

    if "knowledge" in tasks:
        know_res, know_det = eval_knowledge(runner, save_details=save_details)
        result["knowledge"] = know_res
        result["summary"]["knowledge_acc"] = know_res["knowledge_acc"]
        if save_details:
            details["knowledge"] = know_det

    if "ppl" in tasks:
        ppl_res = eval_ppl(runner)
        result["ppl"] = ppl_res
        result["summary"]["wikitext2_ppl"] = ppl_res["wikitext2_ppl"]

    return result, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked quality evaluation suite")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--runner", default=None)
    parser.add_argument("--runner-args", default=None)
    parser.add_argument("--tasks", default="math,knowledge,ppl")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--save-details", default=None)
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    runner_args = json.loads(args.runner_args) if args.runner_args else None
    runner = load_runner(
        model_id=args.model,
        adapter_path=args.adapter,
        draft_model_id=args.draft_model,
        runner_spec=args.runner,
        runner_args=runner_args,
    )

    result, details = run_eval_quality(runner, tasks=tasks, save_details=bool(args.save_details))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")

    if args.save_details:
        det_path = Path(args.save_details)
        det_path.parent.mkdir(parents=True, exist_ok=True)
        det_path.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote details to {det_path}")


if __name__ == "__main__":
    main()
