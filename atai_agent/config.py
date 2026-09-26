"""Runtime configuration read from environment variables and an optional .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.environ.get("ATAI_DATA_DIR", PROJECT_ROOT / "data"))
PROCESSED_DIR = DATA_DIR / "processed"

SPEAKEASY_URL = os.environ.get("SPEAKEASY_URL", "https://speakeasy.ifi.uzh.ch")
SPEAKEASY_USERNAME = os.environ.get("SPEAKEASY_USERNAME", "")
SPEAKEASY_PASSWORD = os.environ.get("SPEAKEASY_PASSWORD", "")
