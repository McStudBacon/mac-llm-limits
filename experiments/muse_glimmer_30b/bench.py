"""Smoke test, speed benchmark, and quick quality eval for Muse-Glimmer-1.5-30B-NVFP4.

Leaves the locked Qwen3-4B harness/ and results/results.tsv untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm.generate import generation_stream, wired_limit
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harness"
EXP_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from eval_quality import extract_math_answer, grade_math  # noqa: E402
from model import load_muse_glimmer_nvfp4  # noqa: E402

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
ASSISTANT_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
EOS_IDS = {200001, 200008}


def _resolve_model_dir(repo_id: str) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            ignore_patterns=["model-00005-of-00005.safetensors"],
            local_files_only=True,
        )
    )


def _resolve_assistant_dir(repo_id: str = ASSISTANT_REPO_ID) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=["config.json", "hf_quant_config.json", "model.safetensors", "model.safetensors.index.json", "README.md"],
            local_files_only=True,
        )
    )


def _load_tokenizer(model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    jinja_path = model_dir / "chat_template.jinja"
    if not tok.chat_template and jinja_path.exists():
        tok.chat_template = jinja_path.read_text(encoding="utf-8")
    return tok


def _format_prompt(tok, user_text: str, reasoning_effort: str = "low") -> List[int]:
    messages = [{"role": "user", "content": user_text}]
    try:
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return list(tok.encode(rendered, add_special_tokens=False))


def _greedy_next_token(model, logits_2d: mx.array, stop_on_eos: bool) -> mx.array:
    """logits_2d: [1, V_or_K] -> scalar original token ID."""
    vec = logits_2d[0]
    if model.lm_head_keep_ids is not None:
        idx = mx.argmax(vec)
        if not stop_on_eos:
            # Mask EOS positions in compact array if ever hit
            tok_id = model.lm_head_keep_ids[idx]
            mask = mx.zeros(vec.shape, dtype=mx.bool_)
            for eid in EOS_IDS:
                mask = mask | (model.lm_head_keep_ids == eid)
            vec = mx.where(mask, mx.array(-1e9, dtype=vec.dtype), vec)
            idx = mx.argmax(vec)
        return model.lm_head_keep_ids[idx]
    if not stop_on_eos:
        idx_ar = mx.arange(vec.shape[-1], dtype=mx.int32)
        mask = mx.zeros(vec.shape, dtype=mx.bool_)
        for eid in EOS_IDS:
            mask = mask | (idx_ar == eid)
        vec = mx.where(mask, mx.array(-1e9, dtype=vec.dtype), vec)
    return mx.argmax(vec)


def generate_greedy(
    model,
    tok,
    prompt_tokens: List[int],
    max_tokens: int = 256,
    stop_on_eos: bool = True,
    prefill_step_size: int = 512,
) -> Dict[str, Any]:
    mx.reset_peak_memory()
    prompt = mx.array(prompt_tokens, dtype=mx.int32)
    n_prompt = int(prompt.size)
    cache = model.make_cache()
    eos_set = EOS_IDS if stop_on_eos else set()

    token_ids: List[int] = []
    finish_reason = "length"
    prompt_tps = 0.0
    prompt_time = 0.0

    def _step(tok_arr: mx.array) -> mx.array:
        with mx.stream(generation_stream):
            h = model.model(tok_arr.reshape(1, 1), cache=cache)
            logits = model.apply_lm_head(h[:, -1:, :], return_compact=True)[0]
            return _greedy_next_token(model, logits, stop_on_eos=stop_on_eos)

    with wired_limit(model, [generation_stream]):
        tic = time.perf_counter()
        with mx.stream(generation_stream):
            processed = 0
            cur = prompt
            while n_prompt - processed > 1:
                remaining = (n_prompt - processed) - 1
                step = min(prefill_step_size, remaining)
                model.model(cur[:step][None], cache=cache)
                mx.eval([c.state for c in cache])
                processed += step
                cur = cur[step:]
                mx.clear_cache()

            y = _step(cur)

        mx.async_eval(y)
        n = 0
        n_gen = 0
        while True:
            if n + 1 < max_tokens:
                next_y = _step(y)
                mx.async_eval(next_y)
            if n == 0:
                mx.eval(y)
                prompt_time = time.perf_counter() - tic
                prompt_tps = n_prompt / prompt_time if prompt_time > 0 else 0.0
                tic = time.perf_counter()
            if n == max_tokens:
                break
            tok_id = int(y.item())
            n_gen = n + 1
            if tok_id in eos_set:
                finish_reason = "stop"
                break
            token_ids.append(tok_id)
            if n_gen == max_tokens:
                finish_reason = "length"
                break
            if n % 128 == 0:
                mx.clear_cache()
            y = next_y
            n += 1

        decode_time = time.perf_counter() - tic

    decode_tps = (n_gen - 1) / decode_time if (decode_time > 0 and n_gen > 1) else 0.0
    peak_mem_gb = float(mx.get_peak_memory() / 1e9)
    text = tok.decode(token_ids, skip_special_tokens=False)
    return {
        "text": text,
        "token_ids": token_ids,
        "prompt_tokens": n_prompt,
        "gen_tokens": n_gen,
        "prefill_tps": float(prompt_tps),
        "decode_tps": float(decode_tps),
        "prefill_sec": float(prompt_time),
        "decode_sec": float(decode_time),
        "peak_memory_gb": peak_mem_gb,
        "finish_reason": finish_reason,
    }


def _stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"median": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": float(statistics.median(vals)),
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def run_smoke(model, tok, reasoning_effort: str, save_ref: Optional[Path]) -> None:
    # Check pre-scale vs post-scale agreement on layer 0 gate_proj
    l0 = model.model.layers[0].mlp
    lin = l0.gate_up_proj if l0.gate_up_proj is not None else l0.gate_proj
    x_test = mx.random.normal((1, 1, model.args.hidden_size)).astype(mx.bfloat16)
    y_pre = lin(x_test)
    y_post = lin.post_scale_forward(x_test)
    mx.eval(y_pre, y_post)
    diff = mx.abs(y_pre.astype(mx.float32) - y_post.astype(mx.float32))
    print(f"Pre-scale vs post-scale check (layer 0 MLP): max_abs={float(mx.max(diff).item()):.5f}, mean_abs={float(mx.mean(diff).item()):.6f}")

    prompts = [
        ("factual", "Name the capital of Australia, its largest city by population, and the year the capital was founded. Be concise."),
        ("python", "Write a Python function `is_balanced(s: str) -> bool` that checks whether parentheses, brackets, and braces in `s` are balanced."),
        ("math", "Compute (37 * 24) - (19 * 13) + 144. Show the steps briefly and give the final integer."),
        ("logic", "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every label is incorrect. You pick one fruit from one box to identify all three. Which box do you pick from and why?"),
    ]
    ref_out = []
    for name, p in prompts:
        ptoks = _format_prompt(tok, p, reasoning_effort=reasoning_effort)
        res = generate_greedy(model, tok, ptoks, max_tokens=192 if name != "factual" else 128)
        print(f"\n--- [{name}] prompt={res['prompt_tokens']} gen={res['gen_tokens']} ({res['decode_tps']:.2f} tok/s, {res['peak_memory_gb']:.2f} GB, {res['finish_reason']}) ---")
        print(res["text"][:600])
        if save_ref is not None:
            ref_out.append({"name": name, "prompt_tokens": ptoks, "token_ids_64": res["token_ids"][:64]})

    if save_ref is not None:
        save_ref.parent.mkdir(parents=True, exist_ok=True)
        save_ref.write_text(json.dumps(ref_out, indent=2), encoding="utf-8")
        print(f"\nSaved smoke reference token IDs to {save_ref}")


def _greedy_next_tokens_batch(model, logits_2d: mx.array, stop_on_eos: bool) -> List[int]:
    """logits_2d: [V_len, vocab_or_K] -> list of original token IDs."""
    if not stop_on_eos:
        if model.lm_head_keep_ids is not None:
            ids_tbl = model.lm_head_keep_ids
            mask = mx.zeros(ids_tbl.shape, dtype=mx.bool_)
            for eid in EOS_IDS:
                mask = mask | (ids_tbl == eid)
            logits_2d = mx.where(mask[None, :], mx.array(-1e9, dtype=logits_2d.dtype), logits_2d)
        else:
            idx_ar = mx.arange(logits_2d.shape[-1], dtype=mx.int32)
            mask = mx.zeros(idx_ar.shape, dtype=mx.bool_)
            for eid in EOS_IDS:
                mask = mask | (idx_ar == eid)
            logits_2d = mx.where(mask[None, :], mx.array(-1e9, dtype=logits_2d.dtype), logits_2d)
    idx = mx.argmax(logits_2d, axis=-1)
    if model.lm_head_keep_ids is not None:
        tok_ids = model.lm_head_keep_ids[idx]
    else:
        tok_ids = idx
    mx.eval(tok_ids)
    return [int(x) for x in tok_ids.tolist()]


def generate_greedy_dflash2(
    model,
    draft,
    tok,
    prompt_tokens: List[int],
    max_tokens: int = 256,
    stop_on_eos: bool = True,
    prefill_step_size: int = 512,
    verify_len: int = 4,
    use_selector: bool = True,
    use_raw_lm_head: bool = True,
    short_draft_block: bool = True,
) -> Dict[str, Any]:
    """Exact greedy decoding accelerated by DFlash-2 parallel block drafting."""
    mx.reset_peak_memory()
    prompt = mx.array(prompt_tokens, dtype=mx.int32)
    n_prompt = int(prompt.size)
    target_cache = model.make_cache(trimmable=True)
    draft_cache = draft.make_cache()
    cap_set = set(draft.args.target_layer_ids)
    eos_set = EOS_IDS if stop_on_eos else set()

    token_ids: List[int] = []
    finish_reason = "length"
    accept_lens: List[int] = []
    draft_ms_list: List[float] = []
    verify_ms_list: List[float] = []

    with wired_limit(model, [generation_stream]):
        tic_pre = time.perf_counter()
        with mx.stream(generation_stream):
            processed = 0
            last_h = None
            while processed < n_prompt:
                step = min(prefill_step_size, n_prompt - processed)
                chunk = prompt[processed : processed + step][None]
                h_c, cap_c = model.model(chunk, cache=target_cache, capture_layers=cap_set)
                ctx_proj = draft.project_context(cap_c)
                draft.ingest_context(ctx_proj, draft_cache, ctx_start_pos=processed)
                last_h = h_c[:, -1:, :]
                mx.eval(
                    last_h,
                    [c.state for c in target_cache],
                    [c.keys for c in draft_cache if c.keys is not None],
                    [c.values for c in draft_cache if c.values is not None],
                )
                processed += step
                mx.clear_cache()

            logits0 = model.apply_lm_head(last_h, return_compact=True)[0]
            y0 = _greedy_next_token(model, logits0, stop_on_eos=stop_on_eos)
            tok0 = int(y0.item())

        prompt_time = time.perf_counter() - tic_pre
        prompt_tps = n_prompt / prompt_time if prompt_time > 0 else 0.0

        tic_dec = time.perf_counter()
        n_gen = 1
        anchor = tok0
        if tok0 in eos_set:
            finish_reason = "stop"
        else:
            token_ids.append(tok0)

        target_offset = n_prompt
        pending_ctx_proj: Optional[mx.array] = None
        pending_ctx_pos = n_prompt

        with mx.stream(generation_stream):
            step_idx = 0
            while finish_reason != "stop" and n_gen < max_tokens:
                remaining = max_tokens - n_gen
                V = max(1, min(verify_len, remaining))

                if V == 1:
                    draft_toks: List[int] = []
                else:
                    td0 = time.perf_counter()
                    draft_toks = draft.draft_block(
                        model,
                        anchor_token_id=anchor,
                        new_ctx_proj=pending_ctx_proj,
                        cache=draft_cache,
                        ctx_start_pos=pending_ctx_pos,
                        blk_start_pos=target_offset,
                        num_draft=V - 1,
                        use_selector=use_selector,
                        use_raw_lm_head=use_raw_lm_head,
                        short_block=short_draft_block,
                    )
                    draft_ms_list.append((time.perf_counter() - td0) * 1000.0)
                    pending_ctx_proj = None

                tv0 = time.perf_counter()
                verify_ids = [anchor] + draft_toks
                inp = mx.array([verify_ids], dtype=mx.int32)
                h_v, cap_v = model.model(inp, cache=target_cache, capture_layers=cap_set)
                logits_v = model.apply_lm_head(h_v, return_compact=True)[0]
                preds = _greedy_next_tokens_batch(model, logits_v, stop_on_eos=stop_on_eos)
                verify_ms_list.append((time.perf_counter() - tv0) * 1000.0)

                n_match = 0
                for j in range(V - 1):
                    if preds[j] == draft_toks[j]:
                        n_match += 1
                    else:
                        break
                n_accept = n_match + 1
                accept_lens.append(n_accept)

                trim_n = V - n_accept
                if trim_n > 0:
                    for c in target_cache:
                        c.trim(trim_n)

                # Save accepted context hidden states to ingest on next draft pass.
                pending_ctx_proj = draft.project_context({k: v[:, :n_accept, :] for k, v in cap_v.items()})
                mx.eval(pending_ctx_proj)
                pending_ctx_pos = target_offset
                target_offset += n_accept

                new_toks = draft_toks[:n_match] + [preds[n_match]]
                for nt in new_toks:
                    n_gen += 1
                    if nt in eos_set:
                        finish_reason = "stop"
                        break
                    token_ids.append(nt)
                    if n_gen >= max_tokens:
                        finish_reason = "length"
                        break
                anchor = new_toks[-1]

                step_idx += 1
                if step_idx % 16 == 0:
                    mx.clear_cache()

        decode_time = time.perf_counter() - tic_dec

    decode_tps = (n_gen - 1) / decode_time if (decode_time > 0 and n_gen > 1) else 0.0
    peak_mem_gb = float(mx.get_peak_memory() / 1e9)
    text = tok.decode(token_ids, skip_special_tokens=False)
    return {
        "text": text,
        "token_ids": token_ids,
        "prompt_tokens": n_prompt,
        "gen_tokens": n_gen,
        "prefill_tps": float(prompt_tps),
        "decode_tps": float(decode_tps),
        "prefill_sec": float(prompt_time),
        "decode_sec": float(decode_time),
        "peak_memory_gb": peak_mem_gb,
        "finish_reason": finish_reason,
        "mean_accept_len": float(np.mean(accept_lens)) if accept_lens else 0.0,
        "draft_ms_mean": float(np.mean(draft_ms_list)) if draft_ms_list else 0.0,
        "verify_ms_mean": float(np.mean(verify_ms_list)) if verify_ms_list else 0.0,
        "verify_steps": len(accept_lens),
    }


def _make_gen_fn(draft, verify_len: int, use_selector: bool, use_raw_lm_head: bool, short_draft_block: bool = True):
    if draft is None:
        return lambda model, tok, ptoks, max_tokens=256, stop_on_eos=True: generate_greedy(
            model, tok, ptoks, max_tokens=max_tokens, stop_on_eos=stop_on_eos
        )
    return lambda model, tok, ptoks, max_tokens=256, stop_on_eos=True: generate_greedy_dflash2(
        model,
        draft,
        tok,
        ptoks,
        max_tokens=max_tokens,
        stop_on_eos=stop_on_eos,
        verify_len=verify_len,
        use_selector=use_selector,
        use_raw_lm_head=use_raw_lm_head,
        short_draft_block=short_draft_block,
    )


def run_check_tokens(model, tok, ref_path: Path, gen_fn=None) -> Dict[str, Any]:
    if gen_fn is None:
        gen_fn = generate_greedy
    refs = json.loads(ref_path.read_text(encoding="utf-8"))
    exact = 0
    details = []
    accept_all = []
    tps_all = []
    draft_all = []
    verify_all = []
    mem_max = 0.0
    total_agree = 0
    total_toks = 0
    for r in refs:
        n_tok = len(r["token_ids_64"])
        res = gen_fn(model, tok, r["prompt_tokens"], max_tokens=n_tok, stop_on_eos=True)
        got = res["token_ids"][:n_tok]
        gold = r["token_ids_64"]
        ok = got == gold
        if ok:
            exact += 1
        prefix = 0
        for a, b in zip(got, gold):
            if a != b:
                break
            prefix += 1
        agree = sum(a == b for a, b in zip(got, gold))
        total_agree += agree
        total_toks += len(gold)
        mem_max = max(mem_max, res["peak_memory_gb"])
        tps_all.append(res["decode_tps"])
        extra = ""
        if "mean_accept_len" in res:
            accept_all.append(res["mean_accept_len"])
            draft_all.append(res["draft_ms_mean"])
            verify_all.append(res["verify_ms_mean"])
            extra = (
                f" | acc={res['mean_accept_len']:.2f} "
                f"draft={res['draft_ms_mean']:.1f}ms verify={res['verify_ms_mean']:.1f}ms "
                f"tps={res['decode_tps']:.2f} mem={res['peak_memory_gb']:.2f}GB"
            )
        details.append({
            "name": r["name"],
            "exact": ok,
            "prefix": prefix,
            "agree": agree,
            "len": n_tok,
            "decode_tps": res["decode_tps"],
            "mean_accept_len": res.get("mean_accept_len"),
            "draft_ms_mean": res.get("draft_ms_mean"),
            "verify_ms_mean": res.get("verify_ms_mean"),
        })
        print(f"  [{r['name']:10s}] {'EXACT' if ok else f'DIFF(prefix={prefix}/{n_tok}, agree={agree}/{n_tok})'}{extra}")
    summary = {
        "exact": exact,
        "total": len(refs),
        "token_agreement": total_agree / total_toks if total_toks else 0.0,
        "decode_tps_mean": float(np.mean(tps_all)) if tps_all else 0.0,
        "peak_memory_gb": mem_max,
        "details": details,
    }
    if accept_all:
        summary["mean_accept_len"] = float(np.mean(accept_all))
        summary["draft_ms_mean"] = float(np.mean(draft_all))
        summary["verify_ms_mean"] = float(np.mean(verify_all))
        print(
            f"Reference token match: {exact}/{len(refs)} (agr={summary['token_agreement']:.4f}) | "
            f"mean_accept={summary['mean_accept_len']:.2f} | "
            f"draft={summary['draft_ms_mean']:.1f}ms verify={summary['verify_ms_mean']:.1f}ms | "
            f"mean_tps={summary['decode_tps_mean']:.2f} | peak_mem={mem_max:.2f}GB"
        )
    else:
        print(f"Reference token match: {exact}/{len(refs)}")
    return summary


def run_speed(model, tok, reasoning_effort: str, repeats: int = 3, prefill_repeats: int = 3, gen_fn=None) -> Dict[str, Any]:
    if gen_fn is None:
        gen_fn = generate_greedy
    sp_rows = [json.loads(l) for l in (REPO_ROOT / "harness" / "eval_sets" / "speed_prompts.jsonl").open("r", encoding="utf-8")]
    decode_prompts = [r for r in sp_rows if r.get("kind") == "decode"]
    prefill_src = next(r["text"] for r in sp_rows if r.get("kind") == "prefill_source")
    src_toks = list(tok.encode(prefill_src, add_special_tokens=False))

    print(f"\nWarmup: 64 -> 32 tokens...")
    w = gen_fn(model, tok, src_toks[:64], max_tokens=32, stop_on_eos=False)
    print(f"  warmup done ({w['decode_tps']:.2f} tok/s, {w['peak_memory_gb']:.2f} GB)")

    print(f"\nDecode suite: {len(decode_prompts)} prompts x {repeats} repeats (max_tokens=256)")
    decode_trials = []
    for p in decode_prompts:
        ptoks = _format_prompt(tok, p["prompt"], reasoning_effort=reasoning_effort)
        for rep in range(repeats):
            res = gen_fn(model, tok, ptoks, max_tokens=256, stop_on_eos=True)
            trial = {k: res[k] for k in ("prompt_tokens", "gen_tokens", "prefill_tps", "decode_tps", "peak_memory_gb", "finish_reason")}
            for ek in ("mean_accept_len", "draft_ms_mean", "verify_ms_mean", "verify_steps"):
                if ek in res:
                    trial[ek] = res[ek]
            trial["prompt_id"] = p["id"]
            trial["repeat"] = rep + 1
            decode_trials.append(trial)
            extra = f" acc={res['mean_accept_len']:.2f} d={res['draft_ms_mean']:.1f}ms v={res['verify_ms_mean']:.1f}ms" if "mean_accept_len" in res else ""
            print(
                f"  [{p['id']} #{rep + 1}] prompt={res['prompt_tokens']} gen={res['gen_tokens']} "
                f"decode={res['decode_tps']:.2f} tok/s prefill={res['prefill_tps']:.1f} tok/s "
                f"mem={res['peak_memory_gb']:.2f} GB{extra} ({res['finish_reason']})"
            )

    decode_stats = _stats([t["decode_tps"] for t in decode_trials])
    decode_mem_max = max(t["peak_memory_gb"] for t in decode_trials)

    prefill_results = {}
    all_mems = [t["peak_memory_gb"] for t in decode_trials]
    for plen in (512, 2048):
        print(f"\nPrefill suite: exact {plen} tokens -> 32 gen tokens x {prefill_repeats} repeats")
        trials = []
        for rep in range(prefill_repeats):
            res = gen_fn(model, tok, src_toks[:plen], max_tokens=32, stop_on_eos=False)
            trial = {k: res[k] for k in ("prompt_tokens", "gen_tokens", "prefill_tps", "decode_tps", "peak_memory_gb", "finish_reason")}
            if "mean_accept_len" in res:
                trial["mean_accept_len"] = res["mean_accept_len"]
            trial["repeat"] = rep + 1
            trials.append(trial)
            all_mems.append(res["peak_memory_gb"])
            print(
                f"  [len={plen} #{rep + 1}] prefill={res['prefill_tps']:.1f} tok/s "
                f"decode={res['decode_tps']:.2f} tok/s mem={res['peak_memory_gb']:.2f} GB"
            )
        prefill_results[str(plen)] = {
            "prefill_tps": _stats([t["prefill_tps"] for t in trials]),
            "decode_tps": _stats([t["decode_tps"] for t in trials]),
            "peak_memory_gb": _stats([t["peak_memory_gb"] for t in trials]),
            "trials": trials,
        }

    summary = {
        "decode_tps": decode_stats["median"],
        "decode_std": decode_stats["std"],
        "decode_min": decode_stats["min"],
        "decode_max": decode_stats["max"],
        "prefill_tps_512": prefill_results["512"]["prefill_tps"]["median"],
        "prefill_tps_2048": prefill_results["2048"]["prefill_tps"]["median"],
        "decode_tps_512": prefill_results["512"]["decode_tps"]["median"],
        "decode_tps_2048": prefill_results["2048"]["decode_tps"]["median"],
        "peak_memory_gb_decode": float(decode_mem_max),
        "peak_memory_gb": float(max(all_mems)),
    }
    if "mean_accept_len" in decode_trials[0]:
        summary["mean_accept_len"] = float(np.mean([t["mean_accept_len"] for t in decode_trials]))
        summary["draft_ms_mean"] = float(np.mean([t["draft_ms_mean"] for t in decode_trials]))
        summary["verify_ms_mean"] = float(np.mean([t["verify_ms_mean"] for t in decode_trials]))
    print("\n=== Speed Summary ===")
    print(f"  decode_tps (median):   {summary['decode_tps']:.2f} tok/s (std={summary['decode_std']:.2f}, range={summary['decode_min']:.2f}-{summary['decode_max']:.2f})")
    if "mean_accept_len" in summary:
        print(f"  mean_accept_len:       {summary['mean_accept_len']:.2f} (draft={summary['draft_ms_mean']:.1f}ms, verify={summary['verify_ms_mean']:.1f}ms)")
    print(f"  prefill_tps_512:       {summary['prefill_tps_512']:.1f} tok/s")
    print(f"  prefill_tps_2048:      {summary['prefill_tps_2048']:.1f} tok/s")
    print(f"  peak_memory_gb_decode: {summary['peak_memory_gb_decode']:.3f} GB")
    print(f"  peak_memory_gb (max):  {summary['peak_memory_gb']:.3f} GB")
    return {"summary": summary, "decode_trials": decode_trials, "prefill_suite": prefill_results}


def run_quality(model, tok, reasoning_effort: str, gen_fn=None, skip_ppl: bool = False) -> Dict[str, Any]:
    if gen_fn is None:
        gen_fn = generate_greedy
    # 1. Quick math: first 10 GSM8K + first 10 MATH-500
    math_rows = [json.loads(l) for l in (REPO_ROOT / "harness" / "eval_sets" / "math_reasoning.jsonl").open("r", encoding="utf-8")]
    gsm = [r for r in math_rows if r["source"] == "gsm8k"][:10]
    m500 = [r for r in math_rows if r["source"] == "math500"][:10]
    subset = gsm + m500
    print(f"\n[Quick Math] 10 GSM8K + 10 MATH-500 (max_tokens=1024, reasoning_effort={reasoning_effort})...")
    gsm_ok = m500_ok = 0
    gen_toks = []
    accept_all = []
    t0 = time.perf_counter()
    for i, item in enumerate(subset):
        prompt = f"Solve the following math problem step by step. Put your final numeric answer inside \\boxed{{}}.\n\nProblem: {item['question']}"
        ptoks = _format_prompt(tok, prompt, reasoning_effort=reasoning_effort)
        res = gen_fn(model, tok, ptoks, max_tokens=1024, stop_on_eos=True)
        ans_text = res["text"].split("to=user<|message|>")[-1] if "to=user<|message|>" in res["text"] else res["text"]
        pred = extract_math_answer(ans_text)
        ok = grade_math(pred, item["answer"])
        gen_toks.append(res["gen_tokens"])
        if "mean_accept_len" in res:
            accept_all.append(res["mean_accept_len"])
        if item["source"] == "gsm8k" and ok:
            gsm_ok += 1
        elif item["source"] == "math500" and ok:
            m500_ok += 1
        extra = f" acc={res['mean_accept_len']:.2f}" if "mean_accept_len" in res else ""
        print(f"  [{i+1:2d}/20] {item['id']:14s} {'OK' if ok else 'MISS'} gold={item['answer']!r} pred={pred!r} toks={res['gen_tokens']} ({res['decode_tps']:.2f} tok/s{extra})")
    math_sec = time.perf_counter() - t0
    acc_str = f" | mean_accept={np.mean(accept_all):.2f}" if accept_all else ""
    print(f"  QUICK MATH: {(gsm_ok+m500_ok)/20:.3f} ({gsm_ok+m500_ok}/20) | GSM8K={gsm_ok}/10 | MATH-500={m500_ok}/10 | avg_toks={np.mean(gen_toks):.1f}{acc_str} | {math_sec:.1f}s")

    result: Dict[str, Any] = {
        "math_acc": (gsm_ok + m500_ok) / 20.0,
        "gsm8k_correct": gsm_ok,
        "math500_correct": m500_ok,
        "avg_gen_tokens": float(np.mean(gen_toks)),
        "math_sec": math_sec,
    }
    if accept_all:
        result["mean_accept_len"] = float(np.mean(accept_all))

    if skip_ppl:
        return result

    # 2. Quick WT2 perplexity: 16 x 512 = 8,192 tokens
    wt_rows = [json.loads(l)["text"] for l in (REPO_ROOT / "harness" / "eval_sets" / "perplexity_wikitext2.jsonl").open("r", encoding="utf-8")]
    wt_toks = list(tok.encode("\n\n".join(wt_rows), add_special_tokens=False))
    n_chunks = 16
    seq_len = 512
    print(f"\n[Quick PPL] WikiText-2 test: {n_chunks} x {seq_len} = {n_chunks*seq_len} tokens...")
    t0 = time.perf_counter()
    tot_nll = 0.0
    tot_pred = 0
    for c in range(n_chunks):
        chunk = wt_toks[c * seq_len : (c + 1) * seq_len]
        logits = model(mx.array([chunk], dtype=mx.int32))[0]  # [512, V]
        tgt = mx.array(chunk[1:], dtype=mx.int32)
        loss = nn.losses.cross_entropy(logits[:-1].astype(mx.float32), tgt, reduction="sum")
        mx.eval(loss)
        tot_nll += float(loss.item())
        tot_pred += len(chunk) - 1
        del logits, loss
        mx.clear_cache()
        if (c + 1) % 4 == 0:
            print(f"  [{c+1:2d}/{n_chunks}] running ppl={math.exp(tot_nll / tot_pred):.4f}")
    ppl_sec = time.perf_counter() - t0
    ppl = math.exp(tot_nll / tot_pred)
    print(f"  QUICK PPL: {ppl:.4f} (avg_nll={tot_nll/tot_pred:.4f}) | {ppl_sec:.1f}s")
    result["wikitext2_ppl_16x512"] = ppl
    result["ppl_sec"] = ppl_sec
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Muse-Glimmer-1.5-30B-NVFP4 in MLX")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--mode", choices=["smoke", "speed", "quality", "check"], default="smoke")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--trim-lm-head", action="store_true")
    parser.add_argument("--dflash2", action="store_true")
    parser.add_argument("--assistant-dir", default=None)
    parser.add_argument("--verify-len", type=int, default=4)
    parser.add_argument("--full-draft-block", action="store_true")
    parser.add_argument("--no-fast-seq", action="store_true")
    parser.add_argument("--no-selector", action="store_true")
    parser.add_argument("--scaled-draft-head", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefill-repeats", type=int, default=3)
    parser.add_argument("--save-ref", default=None)
    parser.add_argument("--check-ref", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else _resolve_model_dir(args.repo_id)
    tok = _load_tokenizer(model_dir)
    t0 = time.perf_counter()
    model = load_muse_glimmer_nvfp4(
        model_dir,
        tokenizer=tok,
        fuse_projections=args.fuse,
        trim_lm_head=args.trim_lm_head,
    )
    draft = None
    if args.dflash2:
        from dflash2 import load_dflash2_nvfp4
        from nvfp4_kernels import patch_nvfp4_fast_seq

        fast_lens = None if args.no_fast_seq else tuple(range(2, 13))
        if fast_lens is not None:
            n_t = patch_nvfp4_fast_seq(model, seq_lens=fast_lens)
            print(f"Target patched {n_t} NVFP4Linears with custom Metal kernel (M=2..12)")
        adir = Path(args.assistant_dir) if args.assistant_dir else _resolve_assistant_dir()
        draft = load_dflash2_nvfp4(
            adir,
            fuse_projections=True,
            fast_seq_lens=None if (args.no_fast_seq or args.full_draft_block) else tuple(range(2, 13)),
        )
    print(f"Model ready in {time.perf_counter() - t0:.1f}s")

    gen_fn = _make_gen_fn(
        draft,
        verify_len=args.verify_len,
        use_selector=not args.no_selector,
        use_raw_lm_head=not args.scaled_draft_head,
        short_draft_block=not args.full_draft_block,
    )

    out: Dict[str, Any] = {
        "repo_id": args.repo_id,
        "fuse": args.fuse,
        "trim_lm_head": args.trim_lm_head,
        "dflash2": args.dflash2,
        "verify_len": args.verify_len if args.dflash2 else None,
        "short_draft_block": (not args.full_draft_block) if args.dflash2 else None,
        "fast_seq": (not args.no_fast_seq) if args.dflash2 else False,
        "use_selector": (not args.no_selector) if args.dflash2 else None,
        "use_raw_lm_head": (not args.scaled_draft_head) if args.dflash2 else None,
        "reasoning_effort": args.reasoning_effort,
        "mode": args.mode,
    }
    if args.mode == "smoke":
        run_smoke(model, tok, args.reasoning_effort, Path(args.save_ref) if args.save_ref else None)
    elif args.mode == "check":
        out["check"] = run_check_tokens(model, tok, Path(args.check_ref), gen_fn=gen_fn)
    elif args.mode == "speed":
        out["speed"] = run_speed(model, tok, args.reasoning_effort, repeats=args.repeats, prefill_repeats=args.prefill_repeats, gen_fn=gen_fn)
    elif args.mode == "quality":
        out["quality"] = run_quality(model, tok, args.reasoning_effort, gen_fn=gen_fn, skip_ppl=args.skip_ppl)

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
