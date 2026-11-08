"""
Named presets of the open-weight chat models the bot can run.

A preset only records what differs between models: the Hugging Face id, the licence
(read from the model card) and the options its chat template needs. The backend is
the same class for all of them, so trying another model is a configuration change:
ATAI_LLM_MODEL takes a preset name or any Hugging Face model id.

All presets are ungated (they download without a Hugging Face account), have a chat
template, and fit the 16 GB of a Tesla T4 in float16.
"""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class ModelPreset:
    name: str
    model_id: str
    licence: str
    parameters: str
    # Extra variables for the chat template, e.g. to turn off a "thinking" mode.
    template_options: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))
    note: str = ""


def _options(**options: Any) -> MappingProxyType:
    return MappingProxyType(options)


_PRESETS = (
    ModelPreset(
        "qwen2.5-0.5b",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "apache-2.0",
        "0.5B",
        note="Fastest; too small to label messages reliably.",
    ),
    ModelPreset(
        "qwen2.5-1.5b",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "apache-2.0",
        "1.5B",
        note="Default: good labels on the dev set, fast even on a CPU.",
    ),
    ModelPreset(
        "qwen2.5-3b",
        "Qwen/Qwen2.5-3B-Instruct",
        "qwen-research (non-commercial)",
        "3B",
    ),
    ModelPreset(
        "qwen3-1.7b",
        "Qwen/Qwen3-1.7B",
        "apache-2.0",
        "1.7B",
        template_options=_options(enable_thinking=False),
        note="Hybrid model; its thinking mode is turned off for short answers.",
    ),
    ModelPreset(
        "qwen3-4b",
        "Qwen/Qwen3-4B-Instruct-2507",
        "apache-2.0",
        "4B",
        note="Instruct version without thinking mode.",
    ),
    ModelPreset("phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "mit", "3.8B"),
    ModelPreset("phi-4-mini", "microsoft/Phi-4-mini-instruct", "mit", "3.8B"),
    ModelPreset("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "apache-2.0", "1.7B"),
)

PRESETS = MappingProxyType({preset.name: preset for preset in _PRESETS})


def resolve_model(name: str) -> ModelPreset:
    """
    The preset called ``name``, or a preset without options for a Hugging Face id.

    Raises ``ValueError`` for a name that is neither, so that a typo in
    ATAI_LLM_MODEL is reported instead of being looked up on the Hub.
    """
    preset = PRESETS.get(name.strip().lower())
    if preset is not None:
        return preset
    if "/" in name:
        return ModelPreset(name, name, "see the model card", "unknown")
    raise ValueError(
        f"Unknown model {name!r}: use a preset ({', '.join(PRESETS)}) or a Hugging Face id"
    )
