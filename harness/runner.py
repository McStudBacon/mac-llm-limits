"""Runner interface and baseline MLX-LM implementation for the locked harness.

Future experiments (TEAL kernels, EAGLE speculative decoding, parallel sampling +
voting, vocab trimming, Core ML drafting) can plug into the locked harness via
`--runner path/to/module.py:factory_name` without editing `harness/`.
"""

from __future__ import annotations

import importlib
import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.sample_utils import make_sampler


@dataclass
class TimedGenResult:
    text: str
    token_ids: List[int]
    prompt_tokens: int
    gen_tokens: int
    prefill_tps: float
    decode_tps: float
    prefill_sec: float
    decode_sec: float
    peak_memory_gb: float
    finish_reason: Optional[str]


@dataclass
class AnswerResult:
    text: str
    token_ids: List[int]
    latency_sec: float
    gen_tokens: int


def _make_eos_suppressor(eos_token_ids) -> Optional[Callable[[mx.array, mx.array], mx.array]]:
    eos_ids = sorted({int(t) for t in (eos_token_ids or [])})
    if not eos_ids:
        return None
    mask_cache: Dict[int, mx.array] = {}

    def _suppress(_tokens: mx.array, logits: mx.array) -> mx.array:
        vocab = logits.shape[-1]
        mask = mask_cache.get(vocab)
        if mask is None:
            idx = mx.arange(vocab, dtype=mx.int32)
            m = mx.zeros((vocab,), dtype=mx.bool_)
            for eid in eos_ids:
                if 0 <= eid < vocab:
                    m = m | (idx == eid)
            mx.eval(m)
            mask = m
            mask_cache[vocab] = mask
        return mx.where(mask, mx.array(-1e9, dtype=logits.dtype), logits)

    return _suppress


class BaselineRunner:
    """Standard MLX-LM runner supporting optional LoRA adapter and draft model."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        draft_model_id: Optional[str] = None,
    ):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.draft_model_id = draft_model_id

        load_kwargs: Dict[str, Any] = {}
        if adapter_path:
            load_kwargs["adapter_path"] = adapter_path
        self.model, self.tokenizer = mlx_lm.load(model_id, **load_kwargs)

        self.draft_model = None
        if draft_model_id:
            self.draft_model, _ = mlx_lm.load(draft_model_id)

        self._greedy_sampler = make_sampler(temp=0.0)
        self._eos_suppressor = _make_eos_suppressor(self.tokenizer.eos_token_ids)

    def format_chat(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))

    def generate_timed(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        stop_on_eos: bool = True,
    ) -> TimedGenResult:
        mx.reset_peak_memory()

        logits_processors = None
        if not stop_on_eos and self._eos_suppressor is not None:
            logits_processors = [self._eos_suppressor]

        kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "sampler": self._greedy_sampler,
        }
        if self.draft_model is not None:
            kwargs["draft_model"] = self.draft_model
        if logits_processors is not None:
            kwargs["logits_processors"] = logits_processors

        text_parts: List[str] = []
        token_ids: List[int] = []
        first_resp = None
        last_resp = None

        for resp in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt_tokens,
            **kwargs,
        ):
            if first_resp is None:
                first_resp = resp
            last_resp = resp
            if resp.text:
                text_parts.append(resp.text)
            if resp.finish_reason != "stop":
                token_ids.append(int(resp.token))

        peak_memory_gb = float(mx.get_peak_memory() / 1e9)
        if last_resp is None or first_resp is None:
            return TimedGenResult(
                text="",
                token_ids=[],
                prompt_tokens=len(prompt_tokens),
                gen_tokens=0,
                prefill_tps=0.0,
                decode_tps=0.0,
                prefill_sec=0.0,
                decode_sec=0.0,
                peak_memory_gb=peak_memory_gb,
                finish_reason="empty",
            )

        prefill_tps = float(first_resp.prompt_tps)
        decode_tps = float(last_resp.generation_tps)
        n_prompt = int(first_resp.prompt_tokens)
        n_gen = int(last_resp.generation_tokens)
        prefill_sec = (n_prompt / prefill_tps) if prefill_tps > 0 else 0.0
        decode_sec = (n_gen / decode_tps) if decode_tps > 0 else 0.0

        return TimedGenResult(
            text="".join(text_parts),
            token_ids=token_ids,
            prompt_tokens=n_prompt,
            gen_tokens=n_gen,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            prefill_sec=prefill_sec,
            decode_sec=decode_sec,
            peak_memory_gb=peak_memory_gb,
            finish_reason=last_resp.finish_reason,
        )

    def generate_answer(
        self,
        prompt: str,
        max_tokens: int,
        category: str = "math",
    ) -> AnswerResult:
        formatted = self.format_chat(prompt)
        prompt_tokens = self.encode(formatted, add_special_tokens=False)
        t0 = time.perf_counter()
        res = self.generate_timed(prompt_tokens, max_tokens=max_tokens, stop_on_eos=True)
        latency_sec = time.perf_counter() - t0
        return AnswerResult(
            text=res.text,
            token_ids=res.token_ids,
            latency_sec=latency_sec,
            gen_tokens=res.gen_tokens,
        )

    def forward_logits(self, token_ids: List[int]) -> mx.array:
        x = mx.array([token_ids], dtype=mx.int32)
        logits = self.model(x)[0]
        mx.eval(logits)
        return logits

    def next_token_logits(self, token_ids: List[int]) -> mx.array:
        return self.forward_logits(token_ids)[-1]

    def chunk_nll(self, token_ids: List[int]) -> Tuple[float, int]:
        if len(token_ids) < 2:
            return 0.0, 0
        logits = self.forward_logits(token_ids)
        targets = mx.array(token_ids[1:], dtype=mx.int32)
        loss = nn.losses.cross_entropy(
            logits[:-1].astype(mx.float32),
            targets,
            reduction="sum",
        )
        mx.eval(loss)
        return float(loss.item()), len(token_ids) - 1


def load_runner(
    model_id: str,
    adapter_path: Optional[str] = None,
    draft_model_id: Optional[str] = None,
    runner_spec: Optional[str] = None,
    runner_args: Optional[Dict[str, Any]] = None,
):
    """Instantiate BaselineRunner or a custom plugin via `module_or_path:factory`."""
    if not runner_spec:
        return BaselineRunner(
            model_id=model_id,
            adapter_path=adapter_path,
            draft_model_id=draft_model_id,
        )

    if ":" not in runner_spec:
        raise ValueError(
            f"Invalid --runner spec {runner_spec!r}; expected 'path/to/mod.py:factory' or 'pkg.mod:factory'"
        )
    mod_spec, factory_name = runner_spec.rsplit(":", 1)
    mod_path = Path(mod_spec)
    if mod_path.exists() or mod_spec.endswith(".py"):
        spec = importlib.util.spec_from_file_location("custom_runner_plugin", mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load runner module from {mod_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_spec)

    factory = getattr(module, factory_name)
    kwargs = dict(runner_args or {})
    return factory(
        model_id=model_id,
        adapter_path=adapter_path,
        draft_model_id=draft_model_id,
        **kwargs,
    )
