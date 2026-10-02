"""Starts the agent: ``python -m atai_agent`` (or ``python main.py``)."""

import logging
import os
import sys

import certifi

from atai_agent import config
from atai_agent.bot import Bot
from atai_agent.router import Router

logger = logging.getLogger("atai_agent")


def setup_logging() -> None:
    """Log to the console and to a file, which keeps a record of every conversation."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.LOG_DIR / "agent.log", encoding="utf-8"),
        ],
    )


def use_certifi_ca_bundle() -> None:
    """Point OpenSSL to the certifi CA bundle unless a bundle is already configured.

    The Speakeasy client logs in through urllib3 with the interpreter's default
    certificate store, which is empty on some Python builds (e.g. the python.org
    installer on macOS) and makes the login fail certificate verification.
    """
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def main() -> None:
    setup_logging()
    use_certifi_ca_bundle()
    if not config.SPEAKEASY_USERNAME or not config.SPEAKEASY_PASSWORD:
        logger.error("SPEAKEASY_USERNAME and SPEAKEASY_PASSWORD must be set (see .env.example).")
        sys.exit(1)

    logger.info("Data directory: %s", config.DATA_DIR)
    try:
        # Loaded before logging in, so the bot is only visible once it can answer.
        router = Router()
    except FileNotFoundError as error:
        logger.error("%s", error)
        sys.exit(1)
    Bot(router).run()


if __name__ == "__main__":
    main()
