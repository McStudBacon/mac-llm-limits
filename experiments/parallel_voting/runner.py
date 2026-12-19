"""Parallel sampling + DeepConf voting + self-verification runner plugin (Track #3).

Plugs directly into locked `harness/` via:
  --runner experiments/parallel_voting/runner.py:build_runner

Inherits `generate_timed`, `forward_logits`, `next_token_logits`, and `chunk_nll`
UNTOUCHED from BaselineRunner (100% bit-identical on B=1 correctness, knowledge, ppl).
Overrides ONLY `generate_answer` using the EXACT same user prompt & chat template.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harness"
EXP_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.append(str(EXP_DIR))

from kernels import patch_model_for_fast_batch  # noqa: E402
from runner import AnswerResult, BaselineRunner  # noqa: E402
from voting import (  # noqa: E402
    Candidate,
    populate_candidate_stats,
    should_early_stop,
    vote_deepconf,
    vote_majority,
    vote_with_self_verify,
)


def _sample_tokens(
    logits: mx.array,
    sampler,
    include_greedy: bool,
) -> Tuple[mx.array, mx.array]:
    """logits: [B, V] -> (chosen_toks [B], chosen_logprobs [B])."""
    B = int(logits.shape[0])
    l_f = logits.astype(mx.float32)
    logp = l_f - mx.logsumexp(l_f, axis=-1, keepdims=True)
    if include_greedy:
        g0 = mx.argmax(logp[0:1], axis=-1)
        if B > 1:
            rest = sampler(logp[1:])
            toks = mx.concatenate([g0, rest], axis=0)
        else:
            toks = g0
    else:
        toks = sampler(logp)
    chosen_lp = logp[mx.arange(B), toks]
    return toks, chosen_lp


class ParallelVotingRunner(BaselineRunner):
    """Fast small-batch parallel sampling with DeepConf confidence-weighted voting."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        draft_model_id: Optional[str] = None,
        mode: str = "fixed",
        batch_size: int = 4,
        stage2_batch: int = 4,
        temp: float = 0.75,
        top_p: float = 0.95,
        vote: str = "deepconf",
        quorum: int = 3,
        min_share: float = 0.75,
        include_greedy: bool = True,
        conf_threshold: float = -0.15,
        use_metal_b4: bool = True,
        seed: int = 42,
        log_path: Optional[str] = None,
    ):
        super().__init__(
            model_id=model_id,
            adapter_path=adapter_path,
            draft_model_id=draft_model_id,
        )
        self.mode = str(mode)
        self.batch_size = int(batch_size)
        self.stage2_batch = int(stage2_batch)
        self.temp = float(temp)
        self.top_p = float(top_p)
        self.vote = str(vote)
        self.quorum = int(quorum)
        self.min_share = float(min_share)
        self.include_greedy = bool(include_greedy)
        self.conf_threshold = float(conf_threshold)
        self.use_metal_b4 = bool(use_metal_b4)
        self.seed = int(seed)
        self.log_path = Path(log_path) if log_path else None

        if self.mode not in ("fixed", "adaptive"):
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'fixed' or 'adaptive'")
        if self.vote not in ("majority", "deepconf", "self_verify"):
            raise ValueError(f"Unknown vote={self.vote!r}")

        self._eos_ids = {int(t) for t in (self.tokenizer.eos_token_ids or [])}
        self._sampler = make_sampler(temp=self.temp, top_p=self.top_p)

        if self.use_metal_b4 and (
            (self.mode == "fixed" and self.batch_size in (2, 4))
            or (self.mode == "adaptive" and self.stage2_batch in (2, 4))
        ):
            n_patched = patch_model_for_fast_batch(self.model, batch_sizes=(2, 4))
            print(f"[ParallelVoting] Patched {n_patched} 4-bit linear layers with Metal qmv_multi (B=2,4)")

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def _clone_prompt_kv(self, cache) -> List[Tuple[mx.array, mx.array, int]]:
        snap: List[Tuple[mx.array, mx.array, int]] = []
        for c in cache:
            off = int(c.offset)
            # Concatenate creates an independent non-aliased tensor copy
            k_copy = mx.concatenate([c.keys[:, :, :off, :]], axis=0)
            v_copy = mx.concatenate([c.values[:, :, :off, :]], axis=0)
            snap.append((k_copy, v_copy, off))
        mx.eval([x for pair in snap for x in (pair[0], pair[1])])
        return snap

    def _make_batch_cache_from_snap(
        self,
        snap: List[Tuple[mx.array, mx.array, int]],
        B: int,
    ):
        cache = make_prompt_cache(self.model)
        for c, (k1, v1, off) in zip(cache, snap):
            if B > 1:
                c.keys = mx.repeat(k1, B, axis=0)
                c.values = mx.repeat(v1, B, axis=0)
            else:
                c.keys = mx.concatenate([k1], axis=0)
                c.values = mx.concatenate([v1], axis=0)
            c.offset = off
        mx.eval([c.state for c in cache])
        return cache

    def _prefill_once(self, prompt_tokens: List[int]) -> Tuple[List[Tuple[mx.array, mx.array, int]], mx.array]:
        with wired_limit(self.model, [generation_stream]):
            with mx.stream(generation_stream):
                cache = make_prompt_cache(self.model)
                logits1 = self.model(mx.array([prompt_tokens], dtype=mx.int32), cache=cache)[:, -1, :]
                mx.eval(logits1, [c.state for c in cache])
                snap = self._clone_prompt_kv(cache)
        return snap, logits1

    def _run_batch_from_snap(
        self,
        snap: List[Tuple[mx.array, mx.array, int]],
        logits1: mx.array,
        B: int,
        max_tokens: int,
        include_greedy: bool,
        index_offset: int = 0,
        quorum: int = 0,
        prior_candidates: Optional[List[Candidate]] = None,
    ) -> Tuple[List[Candidate], bool, int]:
        """Run B parallel trajectories sharing prefilled KV cache snap."""
        seqs: List[List[int]] = [[] for _ in range(B)]
        lps: List[List[float]] = [[] for _ in range(B)]
        done = [False] * B
        early_stopped = False
        steps_run = 0

        with wired_limit(self.model, [generation_stream]):
            cache = self._make_batch_cache_from_snap(snap, B)
            with mx.stream(generation_stream):
                logits_b = mx.repeat(logits1, B, axis=0) if B > 1 else logits1
                y, lp = _sample_tokens(logits_b, self._sampler, include_greedy=include_greedy)
                mx.async_eval(y, lp)

                for step in range(max_tokens):
                    steps_run = step + 1
                    if step + 1 < max_tokens:
                        logits_n = self.model(y[:, None], cache=cache)[:, -1, :]
                        next_y, next_lp = _sample_tokens(
                            logits_n, self._sampler, include_greedy=include_greedy
                        )
                        mx.async_eval(next_y, next_lp)

                    yv = y.tolist()
                    lpv = lp.tolist()
                    all_done = True
                    for b in range(B):
                        if not done[b]:
                            tok = int(yv[b])
                            if tok in self._eos_ids:
                                done[b] = True
                            else:
                                seqs[b].append(tok)
                                lps[b].append(float(lpv[b]))
                                all_done = False

                    if all_done or step + 1 == max_tokens:
                        break

                    # Consensus early-stop check every 16 steps once enough finish
                    if quorum > 0 and (step + 1) % 16 == 0 and sum(done) >= quorum:
                        cur_cands: List[Candidate] = list(prior_candidates or [])
                        for b in range(B):
                            c = Candidate(
                                index=index_offset + b,
                                text=self.tokenizer.decode(seqs[b]) if done[b] else "",
                                token_ids=seqs[b],
                                logprobs=lps[b],
                                done=done[b],
                                source="greedy" if (include_greedy and b == 0) else "sampled",
                            )
                            if done[b]:
                                populate_candidate_stats(c)
                            cur_cands.append(c)
                        if should_early_stop(cur_cands, quorum=quorum, min_share=self.min_share):
                            early_stopped = True
                            break

                    y, lp = next_y, next_lp

        cands: List[Candidate] = []
        for b in range(B):
            c = Candidate(
                index=index_offset + b,
                text=self.tokenizer.decode(seqs[b]),
                token_ids=seqs[b],
                logprobs=lps[b],
                done=done[b],
                source="greedy" if (include_greedy and b == 0) else "sampled",
            )
            populate_candidate_stats(c)
            cands.append(c)
        return cands, early_stopped, steps_run

    def _select_winner(
        self,
        prompt: str,
        candidates: List[Candidate],
    ) -> Tuple[Candidate, Dict[str, Any]]:
        if self.vote == "majority":
            idx, diag = vote_majority(candidates)
        elif self.vote == "self_verify":
            idx, diag = vote_with_self_verify(self.model, self.tokenizer, prompt, candidates)
        else:
            idx, diag = vote_deepconf(candidates)
        by_idx = {c.index: c for c in candidates}
        return by_idx[idx], diag

    def _append_log(self, rec: Dict[str, Any]) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def generate_answer(
        self,
        prompt: str,
        max_tokens: int,
        category: str = "math",
    ) -> AnswerResult:
        # Deterministic per-problem seed
        h = zlib.crc32(prompt.encode("utf-8")) & 0xFFFF
        mx.random.seed(self.seed + h)

        formatted = self.format_chat(prompt)
        prompt_tokens = self.encode(formatted, add_special_tokens=False)
        t0 = time.perf_counter()

        snap, logits1 = self._prefill_once(prompt_tokens)
        escalated = False
        early_stopped = False

        if self.mode == "fixed":
            candidates, early_stopped, steps_run = self._run_batch_from_snap(
                snap=snap,
                logits1=logits1,
                B=self.batch_size,
                max_tokens=max_tokens,
                include_greedy=self.include_greedy,
                index_offset=0,
                quorum=self.quorum,
            )
            winner, diag = self._select_winner(prompt, candidates)
            total_gen_tokens = steps_run * self.batch_size
        else:
            # Stage 1: B=1 greedy
            s1_cands, _, s1_steps = self._run_batch_from_snap(
                snap=snap,
                logits1=logits1,
                B=1,
                max_tokens=max_tokens,
                include_greedy=True,
                index_offset=0,
                quorum=0,
            )
            c0 = s1_cands[0]
            total_gen_tokens = s1_steps
            if c0.done and c0.boxed_raw is not None and c0.mean_logprob >= self.conf_threshold:
                candidates = s1_cands
                winner = c0
                diag = {
                    "method": "adaptive_stage1_accept",
                    "mean_logprob": c0.mean_logprob,
                    "conf_threshold": self.conf_threshold,
                }
            else:
                escalated = True
                s2_cands, early_stopped, s2_steps = self._run_batch_from_snap(
                    snap=snap,
                    logits1=logits1,
                    B=self.stage2_batch,
                    max_tokens=max_tokens,
                    include_greedy=False,
                    index_offset=1,
                    quorum=self.quorum,
                    prior_candidates=s1_cands,
                )
                candidates = s1_cands + s2_cands
                winner, diag = self._select_winner(prompt, candidates)
                total_gen_tokens += s2_steps * self.stage2_batch

        latency_sec = time.perf_counter() - t0

        self._append_log(
            {
                "category": category,
                "mode": self.mode,
                "escalated": escalated,
                "early_stopped": early_stopped,
                "latency_sec": latency_sec,
                "winner_index": winner.index,
                "winner_boxed": winner.boxed_raw,
                "winner_key": winner.canon_key,
                "diag": diag,
                "candidates": [
                    {
                        "index": c.index,
                        "source": c.source,
                        "done": c.done,
                        "gen_len": len(c.token_ids),
                        "boxed_raw": c.boxed_raw,
                        "canon_key": c.canon_key,
                        "mean_logprob": c.mean_logprob,
                        "tail_logprob": c.tail_logprob,
                    }
                    for c in candidates
                ],
            }
        )

        return AnswerResult(
            text=winner.text,
            token_ids=winner.token_ids,
            latency_sec=latency_sec,
            gen_tokens=len(winner.token_ids),
        )


def build_runner(
    model_id: str,
    adapter_path: Optional[str] = None,
    draft_model_id: Optional[str] = None,
    **kwargs: Any,
) -> ParallelVotingRunner:
    return ParallelVotingRunner(
        model_id=model_id,
        adapter_path=adapter_path,
        draft_model_id=draft_model_id,
        **kwargs,
    )

