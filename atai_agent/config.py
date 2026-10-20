"""Runtime configuration read from environment variables and an optional .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Parent of the package: the repository root, or additional_files/ in a submission.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Course data on Nuvolos, shared with other teams and treated as read-only.
NUVOLOS_DATA_DIR = Path("/space_mounts/atai-hs26/dataset")


def _default_data_dir() -> Path:
    return NUVOLOS_DATA_DIR if NUVOLOS_DATA_DIR.is_dir() else PROJECT_ROOT / "data"


DATA_DIR = Path(os.environ.get("ATAI_DATA_DIR") or _default_data_dir())
GRAPH_PATH = Path(os.environ.get("ATAI_GRAPH_PATH") or DATA_DIR / "graph.nt")
CACHE_DIR = Path(os.environ.get("ATAI_CACHE_DIR") or PROJECT_ROOT / "data" / "processed")
LOG_DIR = Path(os.environ.get("ATAI_LOG_DIR") or PROJECT_ROOT / "logs")

SPEAKEASY_URL = os.environ.get("SPEAKEASY_URL", "https://speakeasy.ifi.uzh.ch")
SPEAKEASY_USERNAME = os.environ.get("SPEAKEASY_USERNAME", "")
SPEAKEASY_PASSWORD = os.environ.get("SPEAKEASY_PASSWORD", "")

# Number of messages answered in parallel across chatrooms.
MAX_WORKERS = int(os.environ.get("ATAI_MAX_WORKERS", "8"))

# Entities listed in one factual answer before the rest is summarized as "N more".
MAX_ANSWERS = int(os.environ.get("ATAI_MAX_ANSWERS", "100"))

# Seconds without any data on the event stream after which the connection is
# considered dead and re-established.
STREAM_IDLE_SECONDS = float(os.environ.get("ATAI_STREAM_IDLE_SECONDS", "60"))

# Seconds between checks of the active rooms for messages the event stream did not
# deliver.
CATCH_UP_INTERVAL_SECONDS = float(os.environ.get("ATAI_CATCH_UP_SECONDS", "10"))
