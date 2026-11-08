import importlib

import pytest

from atai_agent import config


def test_default_paths_point_inside_project():
    assert (config.PROJECT_ROOT / "atai_agent").is_dir()
    assert config.CACHE_DIR.is_relative_to(config.PROJECT_ROOT)


def test_answer_cap_comes_from_the_environment(monkeypatch):
    assert config.MAX_ANSWERS == 100
    monkeypatch.setenv("ATAI_MAX_ANSWERS", "250")
    try:
        assert importlib.reload(config).MAX_ANSWERS == 250
    finally:
        monkeypatch.delenv("ATAI_MAX_ANSWERS")
        importlib.reload(config)


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("false", False), ("0", False), ("off", False), ("1", True)],
)
def test_language_model_can_be_disabled_from_the_environment(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv("ATAI_LLM_ENABLED", raising=False)
    else:
        monkeypatch.setenv("ATAI_LLM_ENABLED", value)
    try:
        assert importlib.reload(config).LLM_ENABLED is enabled
    finally:
        monkeypatch.delenv("ATAI_LLM_ENABLED", raising=False)
        importlib.reload(config)


def test_model_weights_go_to_the_cache_directory_unless_hf_home_is_set(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    try:
        assert importlib.reload(config).LLM_CACHE_DIR == config.CACHE_DIR / "huggingface"
        monkeypatch.setenv("HF_HOME", "/tmp/hf")
        assert importlib.reload(config).LLM_CACHE_DIR is None
    finally:
        monkeypatch.delenv("HF_HOME", raising=False)
        importlib.reload(config)
