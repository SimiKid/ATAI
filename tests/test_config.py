import importlib
import os

import pytest

from atai_agent import config


@pytest.fixture
def environment(monkeypatch):
    """
    Lets a test change environment variables and reload the configuration.

    Afterwards the variables are restored first and the configuration is reloaded
    from them, so that later tests see the settings of the real environment (for
    instance HF_HOME, which decides where model weights are cached).
    """
    yield monkeypatch
    monkeypatch.undo()
    importlib.reload(config)


def test_default_paths_point_inside_project():
    assert (config.PROJECT_ROOT / "atai_agent").is_dir()
    assert config.CACHE_DIR.is_relative_to(config.PROJECT_ROOT)


def test_answer_cap_comes_from_the_environment(environment):
    assert config.MAX_ANSWERS == 100
    environment.setenv("ATAI_MAX_ANSWERS", "250")
    assert importlib.reload(config).MAX_ANSWERS == 250


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("false", False), ("0", False), ("off", False), ("1", True)],
)
def test_language_model_can_be_disabled_from_the_environment(environment, value, enabled):
    if value is None:
        environment.delenv("ATAI_LLM_ENABLED", raising=False)
    else:
        environment.setenv("ATAI_LLM_ENABLED", value)
    assert importlib.reload(config).LLM_ENABLED is enabled


def test_model_weights_go_to_the_cache_directory_unless_hf_home_is_set(environment):
    environment.delenv("HF_HOME", raising=False)
    assert importlib.reload(config).LLM_CACHE_DIR == config.CACHE_DIR / "huggingface"
    environment.setenv("HF_HOME", "/tmp/hf")
    assert importlib.reload(config).LLM_CACHE_DIR is None


def test_configuration_matches_the_environment_after_a_reload_test(environment):
    # Run after the tests above in file order: the cache setting follows HF_HOME again.
    assert (config.LLM_CACHE_DIR is None) == bool(os.environ.get("HF_HOME"))
