"""Prepare frozen evaluation datasets in harness/eval_sets/ using HF datasets-server.

Stdlib-only script so dataset preparation is reproducible without extra dependencies.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from config import (
    CORRECTNESS_PROMPTS_PATH,
    EVAL_SETS_DIR,
    KNOWLEDGE_EVAL_PATH,
    MATH_EVAL_PATH,
    PPL_EVAL_PATH,
    PREP_SEED,
    SPEED_PROMPTS_PATH,
)

DS_SERVER = "https://datasets-server.huggingface.co/rows"
SIMPLE_NUM_RE = re.compile(
    r"^\s*-?(?:\d+(?:\.\d+)?|\d+/\d+|\\(?:d|t)?frac\{-?\d+\}\{-?\d+\})\s*$"
)
LETTERS = "ABCDEFGHIJ"

SPEED_DECODE_PROMPTS = [
    {
        "id": "speed_systems_essay",
        "kind": "decode",
        "topic": "systems_engineering",
        "prompt": (
            "Write a thorough technical essay explaining why modern LLM token generation on "
            "unified-memory laptops is memory-bandwidth bound during decode but compute-bound "
            "during prefill. Include concrete arithmetic examples, discuss KV cache growth, "
            "batching tradeoffs, and quantization impacts."
        ),
    },
    {
        "id": "speed_history_analysis",
        "kind": "decode",
        "topic": "historical_analysis",
        "prompt": (
            "Provide a detailed historical analysis of how the shift from vacuum tubes to "
            "transistors and then integrated circuits transformed both the physical design "
            "and economics of computing between 1945 and 1975. Structure your answer with "
            "clear sections covering reliability, power density, manufacturing yield, and software."
        ),
    },
    {
        "id": "speed_algorithm_walkthrough",
        "kind": "decode",
        "topic": "algorithm_design",
        "prompt": (
            "Walk through the design and analysis of an LSM-tree storage engine compared to a "
            "B+ tree. Cover the memtable, write-ahead log, SSTable flushing, compaction strategies "
            "(size-tiered vs leveled), Bloom filters, and read/write/space amplification tradeoffs."
        ),
    },
]

CORRECTNESS_PROMPTS = [
    {
        "id": "corr_01_factual",
        "category": "factual_qa",
        "prompt": "Name the capital of Australia, its largest city by population, and the year the capital was founded. Be concise.",
    },
    {
        "id": "corr_02_arith",
        "category": "arithmetic",
        "prompt": "Compute (37 * 24) - (19 * 13) + 144. Show the steps briefly and give the final integer.",
    },
    {
        "id": "corr_03_python",
        "category": "code_generation",
        "prompt": "Write a Python function `is_balanced(s: str) -> bool` that checks whether parentheses, brackets, and braces in `s` are balanced.",
    },
    {
        "id": "corr_04_logic",
        "category": "logic_puzzle",
        "prompt": "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every label is incorrect. You pick one fruit from one box to identify all three. Which box do you pick from and why?",
    },
    {
        "id": "corr_05_json",
        "category": "structured_output",
        "prompt": 'Return only valid JSON with keys "language", "typing", and "creator" for the programming language Rust.',
    },
    {
        "id": "corr_06_physics",
        "category": "science",
        "prompt": "A car accelerates uniformly from rest at 3 m/s^2 for 6 seconds. What is its final velocity and total distance traveled?",
    },
    {
        "id": "corr_07_summary",
        "category": "technical_summary",
        "prompt": "Summarize the difference between TCP and UDP in three short bullet points focusing on reliability, ordering, and overhead.",
    },
    {
        "id": "corr_08_debug",
        "category": "code_debugging",
        "prompt": "What bug exists in this Python function?\n```python\ndef append_item(x, lst=[]):\n    lst.append(x)\n    return lst\n```",
    },
    {
        "id": "corr_09_sql",
        "category": "sql",
        "prompt": "Write a SQL query to find the top 3 departments by average salary from an `employees(id, dept, salary)` table, including only departments with at least 5 employees.",
    },
    {
        "id": "corr_10_prob",
        "category": "probability",
        "prompt": "You roll two fair six-sided dice. What is the exact probability (as a reduced fraction) that the sum is at least 9?",
    },
    {
        "id": "corr_11_translate",
        "category": "translation",
        "prompt": "Translate into French and Spanish: 'The quick train arrived five minutes before sunset.'",
    },
    {
        "id": "corr_12_complexity",
        "category": "cs_theory",
        "prompt": "Give the average and worst-case time complexity, and auxiliary space complexity, of mergesort and heapsort.",
    },
]


def fetch_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int = 100,
    retries: int = 5,
) -> Dict[str, Any]:
    params = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
    )
    url = f"{DS_SERVER}?{params}"
    delay = 1.5
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "mac-llm-limits-harness/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed fetching {url} after {retries} attempts: {exc}") from exc
            wait = delay * (2 ** attempt)
            print(f"  Retry {attempt + 1}/{retries} for {dataset} offset={offset} after {wait:.1f}s ({exc})")
            time.sleep(wait)
    raise AssertionError("unreachable")


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prep_wikitext2(rng: random.Random) -> List[Dict[str, Any]]:
    print("Fetching WikiText-2 raw test...")
    rows_out: List[Dict[str, Any]] = []
    total_words = 0
    for offset in range(0, 2000, 100):
        data = fetch_rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", offset, 100)
        for item in data.get("rows", []):
            text = item["row"]["text"].strip()
            if not text:
                continue
            rows_out.append({"id": f"wt2_{len(rows_out):04d}", "text": text})
            total_words += len(text.split())
        if len(data.get("rows", [])) < 100:
            break
        time.sleep(0.1)
    if total_words < 45000:
        # Fetch additional pages if needed
        for offset in range(2000, 4400, 100):
            data = fetch_rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", offset, 100)
            rows = data.get("rows", [])
            if not rows:
                break
            for item in rows:
                text = item["row"]["text"].strip()
                if not text:
                    continue
                rows_out.append({"id": f"wt2_{len(rows_out):04d}", "text": text})
                total_words += len(text.split())
            if total_words >= 45000:
                break
            time.sleep(0.1)
    print(f"  WikiText-2: {len(rows_out)} non-empty lines, {total_words} whitespace words")
    write_jsonl(PPL_EVAL_PATH, rows_out)
    return rows_out


def prep_speed_and_correctness(wt2_rows: List[Dict[str, Any]]) -> None:
    print("Writing speed_prompts.jsonl and correctness_prompts.jsonl...")
    # Build a clean ~3,800-word prefill source from WikiText-2 test paragraphs
    # (starting after first few lines to avoid title headings)
    selected_paras: List[str] = []
    words = 0
    for r in wt2_rows[10:]:
        t = r["text"].strip()
        if t.startswith("=") and t.endswith("="):
            continue
        if len(t.split()) < 15:
            continue
        selected_paras.append(t)
        words += len(t.split())
        if words >= 4000:
            break
    prefill_text = "\n\n".join(selected_paras)
    speed_rows = list(SPEED_DECODE_PROMPTS) + [
        {
            "id": "prefill_source",
            "kind": "prefill_source",
            "source": "wikitext-2-raw-v1:test",
            "words": words,
            "text": prefill_text,
        }
    ]
    write_jsonl(SPEED_PROMPTS_PATH, speed_rows)
    write_jsonl(CORRECTNESS_PROMPTS_PATH, CORRECTNESS_PROMPTS)
    print(f"  speed_prompts: {len(SPEED_DECODE_PROMPTS)} decode + 1 prefill_source ({words} words)")
    print(f"  correctness_prompts: {len(CORRECTNESS_PROMPTS)} prompts")


def prep_math(rng: random.Random) -> None:
    print("Fetching GSM8K test (spread offsets)...")
    gsm_pool: List[Dict[str, Any]] = []
    gsm_offsets = [0, 200, 400, 600, 800, 1000, 1200]
    for offset in gsm_offsets:
        data = fetch_rows("openai/gsm8k", "main", "test", offset, 100)
        for i, item in enumerate(data.get("rows", [])):
            row = item["row"]
            ans_text = row["answer"]
            if "####" not in ans_text:
                continue
            final_ans = ans_text.split("####")[-1].strip().replace(",", "")
            if not re.fullmatch(r"-?\d+(?:\.\d+)?", final_ans):
                continue
            gsm_pool.append(
                {
                    "id": f"gsm8k_{offset + i:04d}",
                    "source": "gsm8k",
                    "level": 0,
                    "question": row["question"].strip(),
                    "answer": final_ans,
                }
            )
        time.sleep(0.1)
    rng.shuffle(gsm_pool)
    gsm_selected = sorted(gsm_pool[:30], key=lambda x: x["id"])
    print(f"  GSM8K: sampled {len(gsm_selected)} from pool of {len(gsm_pool)}")

    print("Fetching MATH-500 test (all 500 rows)...")
    math_by_level: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for offset in range(0, 500, 100):
        data = fetch_rows("HuggingFaceH4/MATH-500", "default", "test", offset, 100)
        for i, item in enumerate(data.get("rows", [])):
            row = item["row"]
            ans = str(row["answer"]).strip()
            if not SIMPLE_NUM_RE.match(ans):
                continue
            lvl = int(row["level"])
            if lvl not in (1, 2, 3, 4, 5):
                continue
            math_by_level[lvl].append(
                {
                    "id": f"math500_{offset + i:04d}",
                    "source": "math500",
                    "level": lvl,
                    "subject": row.get("subject", ""),
                    "question": row["problem"].strip(),
                    "answer": ans,
                }
            )
        time.sleep(0.1)

    math_selected: List[Dict[str, Any]] = []
    for lvl in (1, 2, 3, 4, 5):
        pool = math_by_level[lvl]
        if len(pool) < 6:
            raise RuntimeError(f"MATH-500 level {lvl} only had {len(pool)} cleanly parseable items")
        rng.shuffle(pool)
        math_selected.extend(sorted(pool[:6], key=lambda x: x["id"]))

    level_counts = Counter(x["level"] for x in math_selected)
    print(f"  MATH-500: sampled {len(math_selected)}, levels={dict(sorted(level_counts.items()))}")
    write_jsonl(MATH_EVAL_PATH, gsm_selected + math_selected)


def prep_mmlu_pro(rng: random.Random) -> None:
    print("Fetching MMLU-Pro test (strided offsets across 12,032 rows)...")
    # 20 strided offsets of 100 rows => 2,000 rows spanning the whole dataset
    total_rows = 12032
    n_pages = 20
    stride = (total_rows - 100) // (n_pages - 1)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for p in range(n_pages):
        offset = p * stride
        data = fetch_rows("TIGER-Lab/MMLU-Pro", "default", "test", offset, 100)
        for item in data.get("rows", []):
            row = item["row"]
            options = row.get("options") or []
            ans_idx = int(row["answer_index"])
            ans = str(row["answer"]).strip().upper()
            if not (2 <= len(options) <= 10):
                continue
            if ans_idx < 0 or ans_idx >= len(options) or ans != LETTERS[ans_idx]:
                continue
            cat = str(row["category"]).strip()
            by_cat[cat].append(
                {
                    "id": f"mmlu_pro_{row['question_id']}",
                    "category": cat,
                    "question": row["question"].strip(),
                    "options": [str(o).strip() for o in options],
                    "answer": ans,
                    "answer_index": ans_idx,
                }
            )
        time.sleep(0.1)

    cats = sorted(by_cat.keys())
    print(f"  MMLU-Pro pool: {sum(len(v) for v in by_cat.values())} rows across {len(cats)} categories")
    for cat in cats:
        rng.shuffle(by_cat[cat])

    # Stratified round-robin sampling to hit exactly 200 items evenly
    target = 200
    selected: List[Dict[str, Any]] = []
    idx_map = {cat: 0 for cat in cats}
    while len(selected) < target:
        added = False
        for cat in cats:
            if len(selected) >= target:
                break
            i = idx_map[cat]
            if i < len(by_cat[cat]):
                selected.append(by_cat[cat][i])
                idx_map[cat] = i + 1
                added = True
        if not added:
            break

    selected.sort(key=lambda x: (x["category"], x["id"]))
    cat_counts = Counter(x["category"] for x in selected)
    print(f"  MMLU-Pro selected: {len(selected)} across {len(cat_counts)} categories")
    for cat, cnt in sorted(cat_counts.items()):
        print(f"    {cat:22s}: {cnt}")
    write_jsonl(KNOWLEDGE_EVAL_PATH, selected)


def main() -> None:
    EVAL_SETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(PREP_SEED)

    wt2_rows = prep_wikitext2(rng)
    prep_speed_and_correctness(wt2_rows)
    prep_math(rng)
    prep_mmlu_pro(rng)

    print("\nSummary of harness/eval_sets/:")
    total_bytes = 0
    for p in sorted(EVAL_SETS_DIR.glob("*.jsonl")):
        size = p.stat().st_size
        total_bytes += size
        n_lines = sum(1 for _ in p.open("r", encoding="utf-8"))
        print(f"  {p.name:30s} {n_lines:5d} rows  {size / 1024:7.1f} KB")
    print(f"  TOTAL: {total_bytes / 1024:.1f} KB")


if __name__ == "__main__":
    main()
