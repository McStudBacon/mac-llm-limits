"""Fast sweep for EAGLE-3 (zjcxy checkpoint) on the 3 locked decode prompts."""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

HARNESS_DIR = Path(__file__).resolve().parents[2] / "harness"
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS_DIR))
sys.path.append(str(EXP_DIR))

spec = importlib.util.spec_from_file_location("eagle3_runner", str(EXP_DIR / "runner.py"))
rmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rmod)

from draft_model import load_eagle3_draft
from kernels import patch_model_for_fast_seq


def eval_cfg(r, dec_prompts, K, kdt, bits, aux, conf, cache_drafts, cur_state):
    r.num_draft_tokens = K
    r.conf_threshold = conf
    r.min_draft = 1
    r.aux_layers = aux

    if cur_state["kdt"] != kdt:
        patch_model_for_fast_seq(r.model, seq_lens=(2, 3, 4, 5, 6, 7, 8), dtype=kdt)
        cur_state["kdt"] = kdt

    dkey = (bits, aux)
    if dkey not in cache_drafts:
        cache_drafts[dkey] = load_eagle3_draft(
            r.draft_dir,
            draft_bits=bits,
            aux_layers=aux,
        )
    r.draft = cache_drafts[dkey]
    r.draft.aux_layers = aux

    # Warmup
    r.generate_timed(r.encode(r.format_chat("Hi")), max_tokens=24, stop_on_eos=False)
    r.reset_stats()
    tps_list = []
    for p in dec_prompts:
        pt = r.encode(r.format_chat(p["prompt"]), add_special_tokens=False)
        res = r.generate_timed(pt, max_tokens=256, stop_on_eos=True)
        tps_list.append(res.decode_tps)
    st = r.get_stats()
    return statistics.median(tps_list), st["mean_accept_len"], st["draft_ms_per_step"], st["verify_ms_per_step"], tps_list


def main():
    rows = [json.loads(l) for l in open(HARNESS_DIR / "eval_sets/speed_prompts.jsonl") if l.strip()]
    dec_prompts = [r for r in rows if r.get("kind") == "decode"]

    r = rmod.Eagle3Runner(
        model_id="mlx-community/Qwen3-4B-Instruct-2507-4bit",
        draft_dir="models/eagle3_cache/zjcxy",
        num_draft_tokens=2,
        draft_bits=4,
        kernel_dtype="half",
    )
    cache_drafts = {(4, (1, 17, 32)): r.draft}
    cur_state = {"kdt": "half"}

    configs = [
        # 1. Verify aux_layers on zjcxy (K=2, 4bit, half)
        (2, "half", 4, (1, 17, 32), 0.0),
        (2, "half", 4, (1, 18, 32), 0.0),
        (2, "half", 4, (2, 18, 32), 0.0),
        # 2. K x draft_bits sweep
        (1, "half", 4, (1, 17, 32), 0.0),
        (1, "half", 8, (1, 17, 32), 0.0),
        (1, "half", None, (1, 17, 32), 0.0),
        (2, "half", 8, (1, 17, 32), 0.0),
        (2, "half", None, (1, 17, 32), 0.0),
        (3, "half", 4, (1, 17, 32), 0.0),
        (3, "half", 8, (1, 17, 32), 0.0),
        # 3. Dynamic early exit (conf_threshold) on K=2 and K=3
        (2, "half", 4, (1, 17, 32), 0.40),
        (2, "half", 4, (1, 17, 32), 0.60),
        (2, "half", 4, (1, 17, 32), 0.75),
        (3, "half", 4, (1, 17, 32), 0.50),
        (3, "half", 4, (1, 17, 32), 0.65),
        (3, "half", 4, (1, 17, 32), 0.80),
        # 4. Compare float kernel at K=1, 2
        (1, "float", 4, (1, 17, 32), 0.0),
        (2, "float", 4, (1, 17, 32), 0.0),
    ]

    print(f"{'K':>2s} | {'kdt':>5s} | {'bits':>4s} | {'aux':>11s} | {'conf':>4s} | {'med_tps':>7s} | {'acc_len':>7s} | {'ver_ms':>6s} | per_prompt")
    print("-" * 88)
    results = []
    for K, kdt, bits, aux, conf in configs:
        med, acc, dm, vm, plist = eval_cfg(r, dec_prompts, K, kdt, bits, aux, conf, cache_drafts, cur_state)
        bstr = "bf16" if bits is None else f"{bits}bit"
        pstr = ",".join(f"{x:.1f}" for x in plist)
        print(f"{K:2d} | {kdt:5s} | {bstr:>4s} | {str(aux):>11s} | {conf:4.2f} | {med:7.2f} | {acc:7.2f} | {vm:6.2f} | [{pstr}]", flush=True)
        results.append({
            "K": K, "kdt": kdt, "bits": bits, "aux": list(aux), "conf": conf,
            "med_tps": med, "acc_len": acc, "draft_ms": dm, "verify_ms": vm, "per_prompt": plist,
        })

    out = Path("models/eagle3_cache/zjcxy_sweep.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    best = max(results, key=lambda x: x["med_tps"])
    print(f"\nBEST: {best}")


if __name__ == "__main__":
    main()
