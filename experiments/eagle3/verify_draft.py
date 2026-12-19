"""Empirically verify EAGLE-3 forward convention, aux_layers, d2t mapping, and draft quantization.

Tests candidate conventions on a 128-token prefix of a real prompt:
  - aux_layers: (1, 17, 32) vs (2, 18, 33) vs (0, 17, 34)
  - cat_order: emb_hidden vs hidden_emb
  - residual_mode: hidden vs emb
  - d2t_mode: offset vs direct

The exact matching convention jumps to ~60-85% step-1 top-1 agreement with the target model.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache, make_prompt_cache

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from draft_model import load_eagle3_draft, target_forward_with_aux


def inspect_d2t(draft_dir: Path) -> None:
    w = mx.load(str(draft_dir / "model.safetensors"))
    d2t = w["d2t"].tolist()
    print(f"d2t len={len(d2t)}, min={min(d2t)}, max={max(d2t)}")
    print(f"d2t[:20] = {d2t[:20]}")
    print(f"d2t[-10:] = {d2t[-10:]}")
    offs = [i + d2t[i] for i in range(20)]
    print(f"i + d2t[i] [:20] = {offs}")


def eval_convention(
    target,
    draft_dir: Path,
    prompt_tokens: list[int],
    aux_layers,
    cat_order: str,
    residual_mode: str,
    d2t_mode: str,
    draft_bits=None,
) -> float:
    draft = load_eagle3_draft(
        draft_dir,
        draft_bits=draft_bits,
        aux_layers=aux_layers,
        cat_order=cat_order,
        residual_mode=residual_mode,
        d2t_mode=d2t_mode,
    )
    x = mx.array([prompt_tokens], dtype=mx.int32)
    t_logits, h_aux = target_forward_with_aux(target, x, cache=None, aux_layers=aux_layers)
    t_pred = mx.argmax(t_logits[0], axis=-1)  # [L]

    # Token-to-hidden alignment:
    # h_aux[:, i] comes from processing token prompt[i], predicting target token t_pred[i].
    # EAGLE-3 pairs h_aux[:, i] with the embedding of the NEXT token prompt[i+1] (shifted left by 1).
    next_ids = mx.concatenate([x[:, 1:], t_pred[-1:].reshape(1, 1)], axis=1)
    embeds = target.model.embed_tokens(next_ids)
    d_logits, _ = draft.forward_step(embeds, h_aux, cache=None, is_first=True)
    d_pred = draft.map_draft_to_target(mx.argmax(d_logits[0], axis=-1))  # [L]
    mx.eval(t_pred, d_pred)

    # Compare draft prediction at position i (predicting token i+2) vs target greedy at position i+1
    # Specifically, for positions i = 0 .. L-2: target predicts t_pred[i+1] after seeing prompt[i+1].
    t_list = t_pred.tolist()
    d_list = d_pred.tolist()
    agree_shift1 = sum(1 for i in range(len(t_list) - 1) if d_list[i] == t_list[i + 1]) / (len(t_list) - 1)
    agree_shift0 = sum(1 for i in range(len(t_list)) if d_list[i] == t_list[i]) / len(t_list)
    # Also check agreement with ground-truth token prompt[i+2]
    agree_gt2 = sum(1 for i in range(len(prompt_tokens) - 2) if d_list[i] == prompt_tokens[i + 2]) / (len(prompt_tokens) - 2)
    return agree_shift1, agree_shift0, agree_gt2


def bench_draft_latency(target, draft, n_steps: int = 30) -> float:
    kv = KVCache()
    x = mx.array([[100 + i for i in range(128)]], dtype=mx.int32)
    _, h_aux = target_forward_with_aux(target, x, cache=None, aux_layers=draft.aux_layers)
    emb = target.model.embed_tokens(x)
    lg, h = draft.forward_step(emb, h_aux, cache=kv, is_first=True)
    mx.eval(lg, h)

    # Single-step decode latency (is_first=False, skipping fc)
    tok = mx.array([[200]], dtype=mx.int32)
    emb1 = target.model.embed_tokens(tok)
    h1 = h[:, -1:]
    for _ in range(5):
        lg, h1 = draft.forward_step(emb1, h1, cache=kv, is_first=False)
        mx.eval(lg, h1)
        kv.trim(1)

    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        lg, h1 = draft.forward_step(emb1, h1, cache=kv, is_first=False)
        tid = draft.map_draft_to_target(mx.argmax(lg[:, -1:], axis=-1))
        mx.eval(tid, h1)
        times.append((time.perf_counter() - t0) * 1000.0)
        kv.trim(1)
    times.sort()
    return times[len(times) // 2]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft-dir", default="models/eagle3_cache/taobao-mnn")
    parser.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--quick-quant", action="store_true")
    args = parser.parse_args()

    draft_dir = Path(args.draft_dir)
    inspect_d2t(draft_dir)

    target, tok = mlx_lm.load(args.model)
    # Build a 128-token prefix from the locked speed prompt source
    lines = Path("harness/eval_sets/speed_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    src = [json.loads(l) for l in lines if l.strip() and json.loads(l).get("kind") == "prefill_source"][0]["text"]
    prompt_tokens = tok.encode(src, add_special_tokens=False)[:128]
    print(f"\nLoaded {len(prompt_tokens)} tokens for convention verification.")

    if not args.quick_quant:
        candidates = [
            ((1, 17, 32), "emb_hidden", "hidden", "offset"),
            ((2, 18, 33), "emb_hidden", "hidden", "offset"),
            ((1, 17, 32), "hidden_emb", "hidden", "offset"),
            ((2, 18, 33), "hidden_emb", "hidden", "offset"),
            ((1, 17, 32), "emb_hidden", "emb", "offset"),
            ((2, 18, 33), "emb_hidden", "emb", "offset"),
            ((1, 17, 32), "emb_hidden", "hidden", "direct"),
        ]
        print("\n=== Convention Sweep (BF16 draft) ===")
        for aux, cat, res, d2t in candidates:
            s1, s0, gt2 = eval_convention(target, draft_dir, prompt_tokens, aux, cat, res, d2t)
            print(f"  aux={str(aux):12s} cat={cat:10s} res={res:6s} d2t={d2t:6s} -> shift1={s1:.3f}  shift0={s0:.3f}  gt2={gt2:.3f}")

    print("\n=== Draft Quantization Latency & Agreement (aux=(1,17,32), emb_hidden, hidden, offset) ===")
    for bits in [None, 8, 4]:
        d = load_eagle3_draft(draft_dir, draft_bits=bits, aux_layers=(1, 17, 32))
        s1, _, _ = eval_convention(target, draft_dir, prompt_tokens, (1, 17, 32), "emb_hidden", "hidden", "offset", draft_bits=bits)
        ms = bench_draft_latency(target, d)
        label = "bf16" if bits is None else f"{bits}bit"
        print(f"  {label:4s}: step1_agree={s1:.3f}, step_lat={ms:.2f} ms")


if __name__ == "__main__":
    main()
