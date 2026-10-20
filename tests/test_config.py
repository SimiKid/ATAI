import importlib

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
