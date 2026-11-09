"""Loads the language model selected in the configuration."""

import logging
import threading
import time
from concurrent.futures import Future

from atai_agent import config
from atai_agent.llm.base import LanguageModel
from atai_agent.llm.presets import resolve_model

logger = logging.getLogger(__name__)


def load_language_model() -> LanguageModel | None:
    """
    Load the configured language model, or return None when it is disabled or fails.

    The bot must start even without a model, so every load failure (missing library,
    download error, not enough memory) is logged and turned into None. Callers then
    answer without the model.
    """
    if not config.LLM_ENABLED:
        logger.info("Language model disabled by ATAI_LLM_ENABLED.")
        return None
    started = time.perf_counter()
    try:
        model = _load_backend()
    except Exception:
        logger.warning(
            "Could not load the language model %s; continuing without it.",
            config.LLM_MODEL,
            exc_info=True,
        )
        return None
    logger.info(
        "Language model %s loaded in %.1fs (%s)",
        config.LLM_MODEL,
        time.perf_counter() - started,
        getattr(model, "device", "unknown device"),
    )
    return model


def load_language_model_in_background() -> Future[LanguageModel | None]:
    """
    Start ``load_language_model`` in a thread and return its future result.

    The bot can then log in before a slow load has finished. The thread is a daemon:
    stopping the bot does not wait for a load in progress.
    """
    future: Future[LanguageModel | None] = Future()

    def load() -> None:
        future.set_running_or_notify_cancel()
        try:
            future.set_result(load_language_model())
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=load, name="model_loader", daemon=True).start()
    return future


def open_model(name: str, device: str, dtype: str, timeout_seconds: float):
    """
    Load the model called ``name`` (a preset or a Hugging Face id); errors are raised.

    Used by the scripts that measure models; the bot uses ``load_language_model``.
    """
    preset = resolve_model(name)
    started = time.perf_counter()
    # Imported here so that torch is only loaded when a model is actually used.
    from atai_agent.llm.transformers_backend import TransformersChatModel

    logger.info("Imported torch and transformers in %.1fs", time.perf_counter() - started)
    return TransformersChatModel.load(
        preset.model_id,
        device=device,
        dtype=dtype,
        timeout_seconds=timeout_seconds,
        cache_dir=config.LLM_CACHE_DIR,
        template_options=preset.template_options,
    )


def _load_backend() -> LanguageModel:
    return open_model(
        config.LLM_MODEL, config.LLM_DEVICE, config.LLM_DTYPE, config.LLM_TIMEOUT_SECONDS
    )
