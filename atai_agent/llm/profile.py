"""
Chooses how large a chat model the machine that runs the bot can afford.

The guardrail always uses the model of ATAI_LLM_MODEL. The RAG answers, the rewritten
follow-ups and the small talk get a larger model on a machine with the memory for both
("large"), and share the guardrail's model elsewhere ("small"). ATAI_PROFILE forces one
of the two, and ATAI_RAG_LLM_MODEL, when set, names the model itself.
"""

import logging
import os
import platform
from dataclasses import dataclass

from atai_agent import config

logger = logging.getLogger(__name__)

LARGE = "large"
SMALL = "small"
# The chat model of the large profile: on the RAG questions it cites the right place
# and keeps the figures more often than the 1.5B model of the guardrail.
LARGE_CHAT_MODEL = "qwen3-4b"
# Memory from which the large profile is chosen. The bot then holds the graph, the
# 1.5B and the 4B models and the retrieval models, about 16 GB together in float16: a
# Mac with 16 GB of unified memory would swap, one with 24 GB has room to spare.
MIN_UNIFIED_MEMORY_GB = 24
# A GPU holds the models only (about 12 GB in float16): the 16 GB of a Tesla T4 suffice.
MIN_GPU_MEMORY_GB = 14


@dataclass(frozen=True)
class Profile:
    name: str
    reason: str
    # The chat model of the RAG answers and the small talk; empty for the guardrail's.
    chat_model: str


def choose_profile() -> Profile:
    """The profile of this machine, from ATAI_PROFILE and ATAI_RAG_LLM_MODEL."""
    if config.RAG_LLM_MODEL is not None:
        return Profile("custom", "ATAI_RAG_LLM_MODEL is set", config.RAG_LLM_MODEL)
    requested = config.PROFILE
    if requested in (LARGE, SMALL):
        name, reason = requested, "ATAI_PROFILE is set"
    else:
        if requested != "auto":
            logger.warning("Unknown ATAI_PROFILE %r; choosing from the machine.", requested)
        name, reason = _from_the_machine()
    return Profile(name, reason, LARGE_CHAT_MODEL if name == LARGE else "")


def _from_the_machine() -> tuple[str, str]:
    if config.NUVOLOS_DATA_DIR.is_dir():
        return SMALL, "running on Nuvolos"
    if config.LLM_DEVICE == "cpu":
        return SMALL, "the models run on the CPU"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        memory = _memory_gb()
        name = LARGE if memory >= MIN_UNIFIED_MEMORY_GB else SMALL
        return name, f"Apple silicon with {memory:.0f} GB of unified memory"
    gpu = _cuda_memory_gb()
    if gpu is None:
        return SMALL, "no GPU"
    name = LARGE if gpu >= MIN_GPU_MEMORY_GB else SMALL
    return name, f"GPU with {gpu:.0f} GB of memory"


def _memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        return 0.0


def _cuda_memory_gb() -> float | None:
    if not (config.LLM_DEVICE == "auto" or config.LLM_DEVICE.startswith("cuda")):
        return None
    try:
        # Imported here: torch takes seconds to import, and is loaded with the models.
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:
        return None
