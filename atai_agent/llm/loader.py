"""Loads the language model selected in the configuration."""

import logging
import time

from atai_agent import config
from atai_agent.llm.base import LanguageModel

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


def _load_backend() -> LanguageModel:
    # Imported here so that torch is only loaded when a model is actually used.
    from atai_agent.llm.transformers_backend import TransformersChatModel

    return TransformersChatModel.load(
        config.LLM_MODEL,
        device=config.LLM_DEVICE,
        dtype=config.LLM_DTYPE,
        timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        cache_dir=config.LLM_CACHE_DIR,
    )
