"""Tests for the choice of the chat model by machine."""

from pathlib import Path

import pytest

from atai_agent import config
from atai_agent.llm import profile
from atai_agent.llm.profile import LARGE_CHAT_MODEL, choose_profile


@pytest.fixture
def machine(monkeypatch):
    """A Mac with Apple silicon, not on Nuvolos, without any setting."""
    monkeypatch.setattr(config, "RAG_LLM_MODEL", None)
    monkeypatch.setattr(config, "PROFILE", "auto")
    monkeypatch.setattr(config, "LLM_DEVICE", "auto")
    monkeypatch.setattr(config, "NUVOLOS_DATA_DIR", Path("/no/such/directory"))
    monkeypatch.setattr(profile.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(profile.platform, "machine", lambda: "arm64")
    return monkeypatch


def test_a_mac_with_enough_memory_runs_the_large_model(machine):
    machine.setattr(profile, "_memory_gb", lambda: 48.0)
    chosen = choose_profile()
    assert chosen.name == "large" and chosen.chat_model == LARGE_CHAT_MODEL


def test_a_mac_with_16_gb_shares_the_guardrail_model(machine):
    machine.setattr(profile, "_memory_gb", lambda: 16.0)
    chosen = choose_profile()
    assert chosen.name == "small" and chosen.chat_model == ""


def test_nuvolos_runs_the_small_profile(machine, tmp_path):
    machine.setattr(config, "NUVOLOS_DATA_DIR", tmp_path)
    machine.setattr(profile, "_memory_gb", lambda: 64.0)
    assert choose_profile().name == "small"


def test_a_gpu_with_enough_memory_runs_the_large_model(machine):
    machine.setattr(profile.platform, "system", lambda: "Linux")
    machine.setattr(profile, "_cuda_memory_gb", lambda: 15.0)
    assert choose_profile().name == "large"
    machine.setattr(profile, "_cuda_memory_gb", lambda: None)
    assert choose_profile().name == "small"


def test_the_settings_win_over_the_machine(machine):
    machine.setattr(profile, "_memory_gb", lambda: 16.0)
    machine.setattr(config, "PROFILE", "large")
    assert choose_profile().chat_model == LARGE_CHAT_MODEL
    machine.setattr(config, "RAG_LLM_MODEL", "qwen2.5-3b")
    assert choose_profile().chat_model == "qwen2.5-3b"
