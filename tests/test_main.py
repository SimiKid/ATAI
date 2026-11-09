import logging
import threading
import time
from concurrent.futures import Future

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


# --- Startup with a model that loads in the background ---------------------------------


class RecordingRouter:
    def __init__(self, error=None):
        self.models = []
        self.threads = []
        self.error = error

    def use_language_model(self, model):
        self.threads.append(threading.current_thread().name)
        if self.error is not None:
            raise self.error
        self.models.append(model)


def test_model_loaded_before_the_deadline_is_attached_at_once():
    router, model = RecordingRouter(), object()
    future = Future()
    future.set_result(model)
    ready = entry.attach_when_loaded(router, future, time.perf_counter())
    assert ready.is_set()
    assert router.models == [model]
    assert router.threads == [threading.current_thread().name]


def test_model_loaded_late_is_attached_from_the_loader_thread(caplog):
    router, model = RecordingRouter(), object()
    future = Future()
    ready = entry.attach_when_loaded(router, future, time.perf_counter())
    assert not ready.is_set() and router.models == []
    loader = threading.Thread(target=future.set_result, args=(model,), name="model_loader")
    with caplog.at_level(logging.INFO, logger="atai_agent"):
        loader.start()
        assert ready.wait(5)
    assert router.models == [model] and router.threads == ["model_loader"]
    assert "Language model in use" in caplog.text


def test_missing_model_releases_the_wait_without_attaching():
    router = RecordingRouter()
    future = Future()
    future.set_result(None)
    assert entry.attach_when_loaded(router, future, time.perf_counter()).is_set()
    assert router.threads == []


def test_failure_to_attach_the_model_is_logged_and_releases_the_wait(caplog):
    router = RecordingRouter(error=RuntimeError("warm-up failed"))
    future = Future()
    future.set_result(object())
    with caplog.at_level(logging.WARNING, logger="atai_agent"):
        assert entry.attach_when_loaded(router, future, time.perf_counter()).is_set()
    assert "Could not start using the language model" in caplog.text


def test_prefetch_failure_does_not_stop_the_start(monkeypatch, caplog):
    monkeypatch.setattr(config, "LLM_MODEL", "no-such-preset")
    with caplog.at_level(logging.WARNING, logger="atai_agent"):
        entry.prefetch_model_files()
    assert "Could not pre-read" in caplog.text
