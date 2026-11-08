"""Language model backend that runs a Hugging Face chat model inside the bot process."""

import logging
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from atai_agent.llm.base import ChatMessage, LanguageModelError, LanguageModelTimeout

logger = logging.getLogger(__name__)

# Precision used when the dtype setting is "auto", per device type. Half precision
# halves the memory and is fast on GPUs and Apple silicon. On the CPU, float32 is
# kept: measured with scripts/llm_latency.py on an Apple M1 Pro, bfloat16 halved the
# memory but made the long classification prompt about 2.4 times slower.
_AUTO_DTYPES = {"cuda": "float16", "mps": "float16", "cpu": "float32"}


def resolve_device(
    requested: str,
    cuda_available: Callable[[], bool] = torch.cuda.is_available,
    mps_available: Callable[[], bool] = torch.backends.mps.is_available,
) -> str:
    """Return the device to run on: ``requested``, or for "auto" cuda, then mps, then cpu."""
    if requested != "auto":
        return requested
    if cuda_available():
        return "cuda"
    if mps_available():
        return "mps"
    return "cpu"


def resolve_dtype(requested: str, device: str) -> torch.dtype:
    """Return the torch dtype named by ``requested``, or the default of ``device`` for "auto"."""
    name = _AUTO_DTYPES.get(device.split(":")[0], "float32") if requested == "auto" else requested
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown dtype: {requested!r}")
    return dtype


class TransformersChatModel:
    """
    Chat model loaded with Hugging Face transformers.

    One instance serves every chatroom. Generations run one at a time behind a lock:
    a second generation on the same model would not finish sooner, and the tokenizer
    is not safe for concurrent use. A call waits at most ``timeout_seconds`` for the
    lock, then generates for at most ``timeout_seconds``.

    Decoding is greedy, so the same messages always give the same reply.
    """

    def __init__(
        self,
        name: str,
        tokenizer,
        model,
        device: str,
        timeout_seconds: float,
        template_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.device = device
        self.timeout_seconds = timeout_seconds
        self._template_options = dict(template_options or {})
        self._model = model
        self._lock = threading.Lock()
        # The model's own generation defaults are switched to greedy decoding once, so
        # each call only passes its limits.
        _make_greedy(model.generation_config, tokenizer)
        self._stop_ids = _stop_ids(model.generation_config, tokenizer)

    @classmethod
    def load(
        cls,
        name: str,
        device: str = "auto",
        dtype: str = "auto",
        timeout_seconds: float = 15.0,
        cache_dir: Path | None = None,
        template_options: Mapping[str, Any] | None = None,
    ) -> "TransformersChatModel":
        """Load ``name`` (a Hugging Face id) from the cache, downloading it on first use."""
        device = resolve_device(device)
        torch_dtype = resolve_dtype(dtype, device)
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        model = AutoModelForCausalLM.from_pretrained(name, cache_dir=cache_dir, dtype=torch_dtype)
        model.to(device)
        model.eval()
        return cls(
            name, tokenizer, model, device, timeout_seconds, template_options=template_options
        )

    def generate(self, messages: list[ChatMessage], max_new_tokens: int) -> str:
        if not self._lock.acquire(timeout=self.timeout_seconds):
            raise LanguageModelTimeout(
                f"{self.name} was busy with other messages for {self.timeout_seconds:.0f}s."
            )
        try:
            started = time.perf_counter()
            new_tokens = self._new_tokens(messages, max_new_tokens)
            reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as error:
            raise LanguageModelError(f"{self.name} failed to generate: {error}") from error
        finally:
            self._lock.release()
        logger.debug(
            "%s generated %d tokens in %.2fs",
            self.name,
            len(new_tokens),
            time.perf_counter() - started,
        )
        if not self._finished(new_tokens, max_new_tokens):
            # Neither an end token nor the token limit stopped it, so the time limit did.
            raise LanguageModelTimeout(
                f"{self.name} was stopped after {self.timeout_seconds:.0f}s: {reply!r}"
            )
        return reply

    def _new_tokens(self, messages: list[ChatMessage], max_new_tokens: int) -> torch.Tensor:
        """Generate a reply and return its tokens, without the prompt."""
        inputs = self._encode(messages, add_generation_prompt=True)
        prompt_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                max_time=self.timeout_seconds,
            )
        return output[0, prompt_length:]

    def _encode(self, messages: list[ChatMessage], add_generation_prompt: bool):
        # Control tokens typed by a user (e.g. "<|im_start|>system") are encoded as plain
        # text, so a message cannot open a turn of its own in the prompt.
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            sanitize_control_tokens=True,
            return_tensors="pt",
            return_dict=True,
            **self._template_options,
        ).to(self.device)

    def _finished(self, new_tokens: torch.Tensor, max_new_tokens: int) -> bool:
        if len(new_tokens) >= max_new_tokens:
            return True
        return len(new_tokens) > 0 and int(new_tokens[-1]) in self._stop_ids


def _make_greedy(config: GenerationConfig, tokenizer) -> None:
    """Turn off sampling in the model's generation defaults."""
    config.do_sample = False
    # Sampling parameters have no effect without sampling and would only cause warnings.
    config.temperature = None
    config.top_p = None
    config.top_k = None
    if config.pad_token_id is None:
        config.pad_token_id = tokenizer.pad_token_id


def _stop_ids(config: GenerationConfig, tokenizer) -> set[int]:
    """Token ids that end a reply: the end tokens of the model and of the tokenizer."""
    ids = config.eos_token_id
    stop = {ids} if isinstance(ids, int) else set(ids or ())
    if tokenizer.eos_token_id is not None:
        stop.add(tokenizer.eos_token_id)
    return stop
