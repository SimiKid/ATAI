"""Entry point: ``python -m atai_agent``."""

import logging

from atai_agent import config

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.info("Data directory: %s", config.DATA_DIR)
    logger.warning("The Speakeasy bot is not implemented yet.")


if __name__ == "__main__":
    main()
