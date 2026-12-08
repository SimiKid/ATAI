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
# Film ratings of the course dataset (atai_agent/recommend/ratings.py).
ITEM_RATINGS_PATH = DATA_DIR / "item_ratings.csv"
USER_RATINGS_PATH = DATA_DIR / "user_ratings.csv"
# The documents of the RAG stage (scripts/fetch_rag_documents.py). They are not part of
# the course dataset, so they sit in the project's own data directory.
RAG_DIR = Path(os.environ.get("ATAI_RAG_DIR") or PROJECT_ROOT / "data" / "rag")
CACHE_DIR = Path(os.environ.get("ATAI_CACHE_DIR") or PROJECT_ROOT / "data" / "processed")
# The models that find the passages for a question (atai_agent/rag/encoders.py): Hugging
# Face ids. Without them the passages are found by their words alone.
RAG_MODELS_ENABLED = os.environ.get("ATAI_RAG_MODELS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
RAG_EMBEDDING_MODEL = os.environ.get("ATAI_RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RAG_RERANKER_MODEL = os.environ.get("ATAI_RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
# How large a chat model the machine runs (atai_agent/llm/profile.py): "large" writes
# the RAG answers and the small talk with qwen3-4b, "small" with the guardrail's model,
# "auto" chooses from the memory of the machine.
PROFILE = os.environ.get("ATAI_PROFILE", "auto").strip().lower()
# The chat model of the RAG answers (a preset or a Hugging Face id), which overrides the
# profile when set; an empty value uses the model of the guardrail for both.
RAG_LLM_MODEL = os.environ.get("ATAI_RAG_LLM_MODEL")
# The tags a reply starts with: "final" for those of the final evaluation ([FACTUAL],
# [REC.], [GUARDRAILS], [RAG]), "stage3" for the guardrail labels of evaluation 3,
# "none" for no tags (evaluation 4).
TAG_STYLE = os.environ.get("ATAI_TAGS", "final").strip().lower()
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


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


# Open-weight chat model used for the guardrails and for wording answers: a preset of
# atai_agent/llm/presets.py or a Hugging Face model id. Without it, or when it fails
# to load, the bot answers without it.
LLM_ENABLED = _flag("ATAI_LLM_ENABLED", True)
LLM_MODEL = os.environ.get("ATAI_LLM_MODEL", "qwen2.5-1.5b")
# "auto" picks cuda, then mps, then cpu.
LLM_DEVICE = os.environ.get("ATAI_LLM_DEVICE", "auto")
# "auto" picks float16 on cuda and mps and float32 on cpu; any torch dtype name is accepted.
LLM_DTYPE = os.environ.get("ATAI_LLM_DTYPE", "auto")
# Maximum seconds a request waits for the model, and again for its generation: about
# three times the slowest CPU latency measured on a laptop, leaving room for a slower
# server. A request that takes longer is answered without the model.
LLM_TIMEOUT_SECONDS = float(os.environ.get("ATAI_LLM_TIMEOUT_SECONDS", "15"))
# Whether the language model rewords the recommendations of the dialogue
# (recommend/wording.py); off, the dialogue's own sentences are sent.
LLM_RECOMMENDATION_WORDING = _flag("ATAI_LLM_REC_WORDING", True)
# Model weights are downloaded here on first use, unless HF_HOME places the Hugging
# Face cache elsewhere.
LLM_CACHE_DIR = None if os.environ.get("HF_HOME") else CACHE_DIR / "huggingface"
