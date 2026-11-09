"""Starts the agent: ``python -m atai_agent`` (or ``python main.py``)."""

import logging
import os
import sys
import threading
import time
from concurrent.futures import Future

import certifi

from atai_agent import config
from atai_agent.bot import Bot
from atai_agent.llm import LanguageModel, load_language_model_in_background, resolve_model
from atai_agent.llm.prefetch import start_prefetch
from atai_agent.router import Router

logger = logging.getLogger("atai_agent")


def setup_logging() -> None:
    """Log to the console and to a file, which keeps a record of every conversation.

    If the log directory cannot be written, for instance because the submission is
    run from a read-only location, the bot still starts and logs to the console only.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    file_error = None
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(config.LOG_DIR / "agent.log", encoding="utf-8"))
    except OSError as error:
        file_error = error
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    if file_error is not None:
        logger.warning(
            "Logging to the console only: %s is not writable (%s).", config.LOG_DIR, file_error
        )


def log_version() -> None:
    """Log which commit is running, as recorded by scripts/build_submission.py."""
    version_file = config.PROJECT_ROOT / "VERSION"
    try:
        logger.info("Version: %s", version_file.read_text(encoding="utf-8").strip())
    except OSError:
        logger.info("Version: development copy (no VERSION file)")


def use_certifi_ca_bundle() -> None:
    """Point OpenSSL to the certifi CA bundle unless a bundle is already configured.

    The Speakeasy client logs in through urllib3 with the interpreter's default
    certificate store, which is empty on some Python builds (e.g. the python.org
    installer on macOS) and makes the login fail certificate verification.
    """
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def main() -> None:
    started = time.perf_counter()
    setup_logging()
    log_version()
    use_certifi_ca_bundle()
    if not config.SPEAKEASY_USERNAME or not config.SPEAKEASY_PASSWORD:
        logger.error("SPEAKEASY_USERNAME and SPEAKEASY_PASSWORD must be set (see .env.example).")
        sys.exit(1)

    logger.info("Data directory: %s", config.DATA_DIR)
    if config.LLM_ENABLED:
        # Another process reads the model's files from the disk while the graph loads.
        prefetch_model_files()
    try:
        router = Router()
    except FileNotFoundError as error:
        logger.error("%s", error)
        sys.exit(1)
    # The model loads after the graph: both are mostly Python work, which cannot run in
    # parallel in one process (one core on Nuvolos), and competing for the interpreter
    # made the import of torch ten times slower in a test.
    ready = attach_when_loaded(router, load_language_model_in_background(), started)
    # Logging in makes the bot visible, so it waits for the model, but only so long:
    # past the limit the bot answers with rule-based guardrails and template answers
    # until the model takes over.
    if not ready.wait(max(0.0, config.LLM_STARTUP_WAIT_SECONDS - elapsed(started))):
        logger.warning(
            "Language model not ready after %.0fs: logging in with the rule-based "
            "guardrail and template answers until it is.",
            elapsed(started),
        )
    Bot(router).run()


def attach_when_loaded(
    router: Router, model: Future[LanguageModel | None], started: float
) -> threading.Event:
    """
    Give the model to the router once it has loaded; the event is set when that is over.

    The event is also set when the model is disabled or failed to load, so that
    nobody waits for a model that will never come.
    """
    ready = threading.Event()

    def attach(done: Future[LanguageModel | None]) -> None:
        try:
            loaded = done.result()
            if loaded is not None:
                router.use_language_model(loaded)
                logger.info("Language model in use %.1fs after the start", elapsed(started))
        except Exception:
            logger.warning("Could not start using the language model.", exc_info=True)
        finally:
            ready.set()

    # Runs at once when the model is already loaded, else in the loader thread.
    model.add_done_callback(attach)
    return ready


def prefetch_model_files() -> None:
    """Start reading the model's files ahead (see atai_agent/llm/prefetch.py); never fails."""
    try:
        start_prefetch(resolve_model(config.LLM_MODEL).model_id, config.LLM_CACHE_DIR)
    except Exception:
        logger.warning("Could not pre-read the language model files.", exc_info=True)


def elapsed(started: float) -> float:
    return time.perf_counter() - started


if __name__ == "__main__":
    main()
