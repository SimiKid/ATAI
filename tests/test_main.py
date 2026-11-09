import logging

import pytest

from atai_agent import __main__ as entry
from atai_agent import config


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:], root.level = handlers, level


def test_logs_go_to_a_file_when_the_log_directory_is_writable(
    tmp_path, monkeypatch, restore_logging
):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    entry.setup_logging()
    logging.getLogger("atai_agent").info("hello")
    assert "hello" in (tmp_path / "logs" / "agent.log").read_text(encoding="utf-8")


def test_unwritable_log_directory_falls_back_to_the_console(tmp_path, monkeypatch, restore_logging):
    # A file where the directory should be makes creating it fail, as a read-only location would.
    blocked = tmp_path / "logs"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(config, "LOG_DIR", blocked)
    entry.setup_logging()
    handlers = logging.getLogger().handlers
    assert handlers and not any(isinstance(h, logging.FileHandler) for h in handlers)


@pytest.mark.parametrize(
    ("content", "expected"), [("eval-1 (abc123)\n", "eval-1 (abc123)"), (None, "development copy")]
)
def test_version_is_logged(tmp_path, monkeypatch, caplog, content, expected):
    if content is not None:
        (tmp_path / "VERSION").write_text(content, encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    with caplog.at_level(logging.INFO, logger="atai_agent"):
        entry.log_version()
    assert expected in caplog.text


def test_prefetch_failure_does_not_stop_the_start(monkeypatch, caplog):
    monkeypatch.setattr(config, "LLM_MODEL", "no-such-preset")
    with caplog.at_level(logging.WARNING, logger="atai_agent"):
        entry.prefetch_model_files()
    assert "Could not pre-read" in caplog.text
