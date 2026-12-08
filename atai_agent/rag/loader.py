"""Loads the models of the RAG stage after the bot has started."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from atai_agent import config
from atai_agent.llm.profile import choose_profile

logger = logging.getLogger(__name__)


def load_rag_models(
    handler,
    after: threading.Event | None = None,
    share_chat_model: Callable[[Any], None] | None = None,
) -> threading.Thread:
    """
    Give ``handler`` (handlers/rag.py) its models from a background thread.

    Until they have loaded, the passages are found by their words alone and quoted. The
    thread first waits for ``after``, the loading of the chat model: two loads at once
    are slower than one after the other. The chat model of the RAG answers is also
    handed to ``share_chat_model``, for the small talk. Every failure is logged and
    leaves the handler as it is; the bot keeps answering.
    """

    def load() -> None:
        if after is not None:
            after.wait()
        started = time.perf_counter()
        try:
            if config.RAG_MODELS_ENABLED:
                # Imported here so that torch is only loaded when the models are used.
                from atai_agent.rag.encoders import Embedder, Reranker

                handler.use_retrieval_models(
                    Embedder.load(
                        config.RAG_EMBEDDING_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR
                    ),
                    Reranker.load(
                        config.RAG_RERANKER_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR
                    ),
                )
                logger.info(
                    "Retrieval models in use %.1fs after their load began",
                    time.perf_counter() - started,
                )
        except Exception:
            logger.warning("Could not load the retrieval models.", exc_info=True)
        try:
            profile = choose_profile()
            chat_model = profile.chat_model or config.LLM_MODEL
            logger.info(
                "Profile %s (%s): RAG answers and small talk by %s",
                profile.name,
                profile.reason,
                chat_model,
            )
            if config.LLM_ENABLED and profile.chat_model:
                from atai_agent.llm import open_model

                model = open_model(
                    profile.chat_model,
                    config.LLM_DEVICE,
                    config.LLM_DTYPE,
                    config.LLM_TIMEOUT_SECONDS,
                )
                handler.use_language_model(model, own=True)
                logger.info("RAG answers written by %s", profile.chat_model)
                if share_chat_model is not None:
                    share_chat_model(model)
        except Exception:
            logger.warning("Could not load the chat model of the RAG answers.", exc_info=True)

    thread = threading.Thread(target=load, name="rag_loader", daemon=True)
    thread.start()
    return thread
