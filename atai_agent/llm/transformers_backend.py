"""Language model backend that runs a Hugging Face chat model inside the bot process."""

import copy
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

from atai_agent.llm.base import ChatMessage, LanguageModelError, LanguageModelTimeout

logger = logging.getLogger(__name__)

# Precision used when the dtype setting is "auto", per device type. Half precision
# halves the memory and is fast on GPUs and Apple silicon. On the CPU, float32 is
# kept: measured with scripts/llm_latency.py on an Apple M1 Pro, bfloat16 halved the
# memory but made the long classification prompt about 2.4 times slower.
_AUTO_DTYPES = {"cuda": "float16", "mps": "float16", "cpu": "float32"}
# Prompt prefixes whose attention cache is kept: one each for the guardrail, the answer
# wording, the small talk, the RAG answers and follow-ups, the dialogue answers and the
# recommendation wording when they share the model. About 75 MB each for a 1,300-token
# prefix in float32; with fewer, they push each other out and each call pays its prefix.
MAX_CACHED_PREFIXES = 8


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

    Callers such as the guardrail send the same long instructions and examples with
    every message. The attention cache of everything before the last message is
    computed once and reused, so only the new message is processed (``cache_prefixes``).
    """

    def __init__(
        self,
        name: str,
        tokenizer,
        model,
        device: str,
        timeout_seconds: float,
        cache_prefixes: bool = True,
        template_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.device = device
        self.timeout_seconds = timeout_seconds
        self.cache_prefixes = cache_prefixes
        self._template_options = dict(template_options or {})
        self._model = model
        self._lock = threading.Lock()
        self._prefix_caches: OrderedDict[tuple[int, ...], DynamicCache] = OrderedDict()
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
        """
        Load ``name`` (a Hugging Face id) from the cache, downloading it on first use.

        The seconds of each stage are logged: a cold start on Nuvolos once spent five
        minutes outside the reading of the weights, and the stages show where.
        """
        stages = _Stages()
        device = resolve_device(device)
        torch_dtype = resolve_dtype(dtype, device)
        if device.startswith("cuda"):
            # Creates the CUDA context now, so that its cost is not counted as moving
            # the weights.
            torch.zeros(1, device=device)
            stages.done("CUDA setup")
        tokenizer, model = _from_cache_or_hub(name, cache_dir, torch_dtype, stages)
        model.to(device)
        model.eval()
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        stages.done(f"moving to {device}")
        logger.info("%s loaded: %s", name, stages)
        if device.startswith("cuda"):
            logger.info("%s", _describe_gpu(device))
        return cls(
            name, tokenizer, model, device, timeout_seconds, template_options=template_options
        )

    def generate(
        self,
        messages: list[ChatMessage],
        max_new_tokens: int,
        reply_prefix: str = "",
        stop: Callable[[str], bool] | None = None,
    ) -> str:
        if not self._lock.acquire(timeout=self.timeout_seconds):
            raise LanguageModelTimeout(
                f"{self.name} was busy with other messages for {self.timeout_seconds:.0f}s."
            )
        criterion = _StopWhen(self.tokenizer, reply_prefix, stop) if stop is not None else None
        try:
            started = time.perf_counter()
            new_tokens = self._new_tokens(messages, max_new_tokens, reply_prefix, criterion)
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            reply = (reply_prefix + text).strip()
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
        stopped_on_request = criterion is not None and criterion.triggered
        if not stopped_on_request and not self._finished(new_tokens, max_new_tokens):
            # Neither an end token nor the token limit stopped it, so the time limit did.
            raise LanguageModelTimeout(
                f"{self.name} was stopped after {self.timeout_seconds:.0f}s: {reply!r}"
            )
        return reply

    def _new_tokens(
        self,
        messages: list[ChatMessage],
        max_new_tokens: int,
        reply_prefix: str = "",
        criterion: "_StopWhen | None" = None,
    ) -> torch.Tensor:
        """Generate a reply and return its tokens, without the prompt and the reply prefix."""
        inputs = self._encode(messages, add_generation_prompt=True)
        if reply_prefix:
            # The start of the reply is appended to the prompt as if it had been generated.
            prefix = self.tokenizer(reply_prefix, add_special_tokens=False, return_tensors="pt")
            prefix_ids = prefix["input_ids"].to(self.device)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], prefix_ids], dim=1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        prompt_length = inputs["input_ids"].shape[1]
        options = {}
        if criterion is not None:
            criterion.prompt_length = prompt_length
            options["stopping_criteria"] = StoppingCriteriaList([criterion])
        if self.cache_prefixes and len(messages) > 1:
            cache = self._prefix_cache(messages[:-1], inputs["input_ids"][0])
            if cache is not None:
                # Generation extends the cache it is given, so it gets a copy.
                options["past_key_values"] = copy.deepcopy(cache)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                max_time=self.timeout_seconds,
                **options,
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

    def _prefix_cache(self, prefix: list[ChatMessage], prompt_ids: torch.Tensor):
        """
        The attention cache of the ``prefix`` messages, computed on first use.

        Returns None when the prompt does not start with the tokens of the prefix
        alone, which a chat template could cause; the prompt is then processed whole.
        """
        inputs = self._encode(prefix, add_generation_prompt=False)
        key = tuple(inputs["input_ids"][0].tolist())
        if len(key) >= len(prompt_ids) or tuple(prompt_ids[: len(key)].tolist()) != key:
            return None
        if key in self._prefix_caches:
            self._prefix_caches.move_to_end(key)
            return self._prefix_caches[key]
        started = time.perf_counter()
        with torch.inference_mode():
            cache = self._model(**inputs, past_key_values=DynamicCache(), use_cache=True)
        self._prefix_caches[key] = cache.past_key_values
        if len(self._prefix_caches) > MAX_CACHED_PREFIXES:
            self._prefix_caches.popitem(last=False)
        logger.info(
            "%s cached a prompt prefix of %d tokens in %.1fs",
            self.name,
            len(key),
            time.perf_counter() - started,
        )
        return cache.past_key_values

    def _finished(self, new_tokens: torch.Tensor, max_new_tokens: int) -> bool:
        if len(new_tokens) >= max_new_tokens:
            return True
        return len(new_tokens) > 0 and int(new_tokens[-1]) in self._stop_ids


class _Stages:
    """Seconds spent in the successive stages of a load, written out for the log."""

    def __init__(self) -> None:
        self._last = time.perf_counter()
        self._parts: list[str] = []

    def done(self, stage: str) -> None:
        now = time.perf_counter()
        self._parts.append(f"{stage} {now - self._last:.1f}s")
        self._last = now

    def __str__(self) -> str:
        return ", ".join(self._parts)


def _describe_gpu(device: str) -> str:
    """
    The GPU and whether torch ships compiled kernels for it.

    Without them, the driver compiles the kernels on their first use, which makes the
    first start much slower than the following ones.
    """
    major, minor = torch.cuda.get_device_capability(device)
    architecture = f"sm_{major}{minor}"
    built = architecture in torch.cuda.get_arch_list()
    return (
        f"GPU {torch.cuda.get_device_name(device)} ({architecture}), torch {torch.__version__} "
        f"with CUDA {torch.version.cuda}: "
        + ("kernels built for this GPU" if built else "no kernels built for this GPU")
    )


def _from_cache_or_hub(name: str, cache_dir: Path | None, dtype: torch.dtype, stages: _Stages):
    """
    Load the tokenizer and the model from the local cache, or else from the Hub.

    Loading from the Hub checks every file online even when it is cached, which took
    about 7 seconds on Nuvolos; the cache alone needs no network at all.
    """
    try:
        return _load(name, cache_dir, dtype, stages, local_files_only=True)
    except OSError:
        logger.info("%s is not fully cached, loading it from the Hugging Face Hub", name)
        return _load(name, cache_dir, dtype, stages, local_files_only=False)


def _load(
    name: str, cache_dir: Path | None, dtype: torch.dtype, stages: _Stages, local_files_only: bool
):
    tokenizer = AutoTokenizer.from_pretrained(
        name, cache_dir=cache_dir, local_files_only=local_files_only
    )
    stages.done("tokenizer")
    model = AutoModelForCausalLM.from_pretrained(
        name, cache_dir=cache_dir, dtype=dtype, local_files_only=local_files_only
    )
    stages.done("weights")
    return tokenizer, model


class _StopWhen(StoppingCriteria):
    """Ends a generation as soon as a condition on the reply so far holds."""

    def __init__(self, tokenizer, reply_prefix: str, condition: Callable[[str], bool]) -> None:
        self.tokenizer = tokenizer
        self.reply_prefix = reply_prefix
        self.condition = condition
        self.prompt_length = 0
        self.triggered = False

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> torch.BoolTensor:
        text = self.tokenizer.decode(input_ids[0, self.prompt_length :], skip_special_tokens=True)
        self.triggered = bool(self.condition(self.reply_prefix + text))
        return torch.full((input_ids.shape[0],), self.triggered, device=input_ids.device)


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
