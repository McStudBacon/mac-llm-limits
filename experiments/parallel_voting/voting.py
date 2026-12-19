"""Confidence-weighted voting, early stopping, and self-verification for Track #3.

No access to harness/ or ground-truth answers — purely model-internal signals:
- Filtered voting: only trajectories containing `\\boxed{...}` cast votes.
- Canonical numeric grouping: equates `70,000` == `70000`, `\\frac{3}{4}` == `0.75`.
- DeepConf / CISC confidence weighting: w_i = exp(mean_logprob_i).
- Optional single-forward-pass top-2 self-verification when top-2 answers are close.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx


@dataclass
class Candidate:
    index: int
    text: str
    token_ids: List[int]
    logprobs: List[float]
    done: bool  # True if stopped on EOS
    source: str = "sampled"  # "greedy" or "sampled"
    boxed_raw: Optional[str] = None
    canon_key: Optional[str] = None
    mean_logprob: float = -10.0
    tail_logprob: float = -10.0  # mean logprob over last 32 generated tokens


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
    val = "".join(out).strip()
    return val if val else None


def canonicalize_answer(raw: Optional[str]) -> Optional[str]:
    """Normalize equivalent numeric forms into a canonical hashable string key."""
    if raw is None:
        return None
    s = raw.strip()
    s = s.replace("$", "").replace("\\$", "")
    s = s.replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("−", "-")
    s = s.strip().rstrip(".")
    s = s.replace("\\%", "").replace("%", "").strip()

    frac_m = re.fullmatch(
        r"(-?)\s*\\(?:d|t)?frac\{\s*([^}]+)\s*\}\{\s*([^}]+)\s*\}",
        s,
    )
    if frac_m:
        sign, num, den = frac_m.groups()
        s = f"{sign}({num.strip()})/({den.strip()})"
    frac_short = re.fullmatch(r"(-?)\s*\\(?:d|t)?frac\s*(-?\d)\s*(\d)", s)
    if frac_short:
        sign, num, den = frac_short.groups()
        s = f"{sign}{num}/{den}"

    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner.count("(") == inner.count(")"):
            s = inner
        else:
            break
    s = s.strip()
    if not s:
        return None

    # Exact Fraction canonicalization
    pf = re.fullmatch(r"(-?)\(\s*(-?\d+(?:\.\d+)?)\s*\)/\(\s*(-?\d+(?:\.\d+)?)\s*\)", s)
    if pf:
        sign, ns, ds = pf.groups()
        try:
            den = Fraction(ds)
            if den != 0:
                val = Fraction(ns) / den
                if sign == "-":
                    val = -val
                return f"F:{val.numerator}/{val.denominator}"
        except (ValueError, ZeroDivisionError):
            pass

    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?", s):
        try:
            if "/" in s:
                ns, ds = s.split("/", 1)
                den = Fraction(ds)
                if den != 0:
                    val = Fraction(ns) / den
                    return f"F:{val.numerator}/{val.denominator}"
            else:
                val = Fraction(s)
                return f"F:{val.numerator}/{val.denominator}"
        except (ValueError, ZeroDivisionError):
            pass

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s+[A-Za-z][A-Za-z\s]*", s)
    if m:
        try:
            val = Fraction(m.group(1))
            return f"F:{val.numerator}/{val.denominator}"
        except ValueError:
            pass

    return "S:" + re.sub(r"\s+", " ", s.lower())


def populate_candidate_stats(cand: Candidate) -> None:
    cand.boxed_raw = extract_last_boxed(cand.text)
    cand.canon_key = canonicalize_answer(cand.boxed_raw)
    if cand.logprobs:
        cand.mean_logprob = float(sum(cand.logprobs) / len(cand.logprobs))
        tail = cand.logprobs[-32:]
        cand.tail_logprob = float(sum(tail) / len(tail))
    else:
        cand.mean_logprob = -10.0
        cand.tail_logprob = -10.0


def should_early_stop(
    candidates: List[Candidate],
    quorum: int,
    min_share: float = 0.75,
) -> bool:
    """Stop once all done OR >= quorum finished boxed traces agree with >= min_share."""
    if all(c.done for c in candidates):
        return True
    if quorum <= 0:
        return False
    finished_boxed = [c for c in candidates if c.done and c.canon_key is not None]
    if len(finished_boxed) < quorum:
        return False
    counts: Dict[str, int] = defaultdict(int)
    for c in finished_boxed:
        counts[c.canon_key] += 1
    top_count = max(counts.values())
    return top_count >= quorum and (top_count / len(finished_boxed)) >= min_share


def _pick_rep_for_key(cands_for_key: List[Candidate]) -> Candidate:
    # Prefer EOS-finished trace, then highest mean_logprob, then lowest index
    return max(
        cands_for_key,
        key=lambda c: (1 if c.done else 0, c.mean_logprob, -c.index),
    )


def vote_majority(candidates: List[Candidate]) -> Tuple[int, Dict[str, Any]]:
    boxed = [c for c in candidates if c.canon_key is not None]
    if not boxed:
        return candidates[0].index, {"method": "majority", "fallback": "no_boxed", "n_boxed": 0}

    groups: Dict[str, List[Candidate]] = defaultdict(list)
    for c in boxed:
        groups[c.canon_key].append(c)

    ranked = sorted(
        groups.items(),
        key=lambda kv: (
            len(kv[1]),
            max(c.mean_logprob for c in kv[1]),
            -min(c.index for c in kv[1]),
        ),
        reverse=True,
    )
    win_key, win_group = ranked[0]
    rep = _pick_rep_for_key(win_group)
    return rep.index, {
        "method": "majority",
        "winner_key": win_key,
        "n_boxed": len(boxed),
        "groups": {k: len(v) for k, v in ranked},
    }


def vote_deepconf(
    candidates: List[Candidate],
    weight_field: str = "mean_logprob",
    temp: float = 1.0,
) -> Tuple[int, Dict[str, Any]]:
    """DeepConf / CISC confidence-weighted voting over boxed candidates."""
    boxed = [c for c in candidates if c.canon_key is not None]
    if not boxed:
        return candidates[0].index, {"method": "deepconf", "fallback": "no_boxed", "n_boxed": 0}

    groups: Dict[str, List[Candidate]] = defaultdict(list)
    weights: Dict[str, float] = defaultdict(float)
    for c in boxed:
        score = getattr(c, weight_field)
        w = math.exp(max(-20.0, min(0.0, score / max(temp, 1e-6))))
        groups[c.canon_key].append(c)
        weights[c.canon_key] += w

    ranked = sorted(
        weights.items(),
        key=lambda kv: (kv[1], len(groups[kv[0]]), -min(c.index for c in groups[kv[0]])),
        reverse=True,
    )
    win_key = ranked[0][0]
    rep = _pick_rep_for_key(groups[win_key])
    close = len(ranked) >= 2 and ranked[1][1] >= 0.40 * ranked[0][1]
    return rep.index, {
        "method": "deepconf",
        "weight_field": weight_field,
        "winner_key": win_key,
        "n_boxed": len(boxed),
        "close_top2": close,
        "groups": {k: {"count": len(groups[k]), "weight": float(w)} for k, w in ranked},
        "ranked_keys": [(k, float(w)) for k, w in ranked],
    }


def _single_token_id(tokenizer, word: str) -> int:
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"Verifier token {word!r} mapped to {len(ids)} tokens: {ids}")
    return int(ids[0])


def self_verify_score(
    model,
    tokenizer,
    question_prompt: str,
    candidate_text: str,
    yes_id: int,
    no_id: int,
) -> float:
    """Single forward-pass P('Yes') / (P('Yes') + P('No')) verifier score."""
    msg = (
        f"Question:\n{question_prompt}\n\n"
        f"Proposed solution:\n{candidate_text}\n\n"
        "Is the proposed final answer mathematically correct? Reply with only Yes or No."
    )
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(formatted, add_special_tokens=False)
    logits = model(mx.array([ids], dtype=mx.int32))[0, -1]
    mx.eval(logits)
    ly = float(logits[yes_id].item())
    ln = float(logits[no_id].item())
    m = max(ly, ln)
    py = math.exp(ly - m)
    pn = math.exp(ln - m)
    return py / (py + pn)


def vote_with_self_verify(
    model,
    tokenizer,
    question_prompt: str,
    candidates: List[Candidate],
    close_ratio: float = 0.40,
) -> Tuple[int, Dict[str, Any]]:
    """DeepConf voting with single-pass self-verification tie-breaker on close top-2."""
    win_idx, diag = vote_deepconf(candidates)
    if diag.get("fallback") or len(diag.get("ranked_keys", [])) < 2:
        diag["verified"] = False
        return win_idx, diag

    (k1, w1), (k2, w2) = diag["ranked_keys"][0], diag["ranked_keys"][1]
    if w2 < close_ratio * w1:
        diag["verified"] = False
        return win_idx, diag

    yes_id = _single_token_id(tokenizer, "Yes")
    no_id = _single_token_id(tokenizer, "No")
    g1 = [c for c in candidates if c.canon_key == k1]
    g2 = [c for c in candidates if c.canon_key == k2]
    rep1 = _pick_rep_for_key(g1)
    rep2 = _pick_rep_for_key(g2)

    p1 = self_verify_score(model, tokenizer, question_prompt, rep1.text, yes_id, no_id)
    p2 = self_verify_score(model, tokenizer, question_prompt, rep2.text, yes_id, no_id)

    s1 = w1 * (p1 + 0.05)
    s2 = w2 * (p2 + 0.05)
    winner = rep1 if s1 >= s2 else rep2
    diag.update(
        {
            "method": "self_verify",
            "verified": True,
            "verify_p1": p1,
            "verify_p2": p2,
            "verify_s1": s1,
            "verify_s2": s2,
            "flipped": (winner.index != win_idx),
        }
    )
    return winner.index, diag

