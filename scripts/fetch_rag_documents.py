"""
Download the two documents of the RAG stage into the data directory.

    python scripts/fetch_rag_documents.py

The EU Artificial Intelligence Act comes from the Publications Office of the EU, which
serves the Official Journal text to programs (the EUR-Lex page of the course link does
not); the encyclical Magnifica Humanitas comes from vatican.va. The files stay out of
the repository, like the rest of the course data.
"""

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent import config  # noqa: E402
from atai_agent.rag.documents import (  # noqa: E402
    AI_ACT_FILE,
    ENCYCLICAL_FILE,
    parse_ai_act,
    parse_encyclical,
)

# Regulation (EU) 2024/1689 by its CELEX number, in English, as XHTML.
AI_ACT_URL = "http://publications.europa.eu/resource/celex/32024R1689"
AI_ACT_HEADERS = {"Accept": "application/xhtml+xml, text/html", "Accept-Language": "eng"}
ENCYCLICAL_URL = (
    "https://www.vatican.va/content/leo-xiv/en/encyclicals/documents/"
    "20260515-magnifica-humanitas.html"
)
TIMEOUT_SECONDS = 60


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--directory", type=Path, default=config.RAG_DIR)
    parser.add_argument("--force", action="store_true", help="download files that exist too")
    arguments = parser.parse_args()
    arguments.directory.mkdir(parents=True, exist_ok=True)
    documents = (
        (AI_ACT_FILE, AI_ACT_URL, AI_ACT_HEADERS, parse_ai_act),
        (ENCYCLICAL_FILE, ENCYCLICAL_URL, {}, parse_encyclical),
    )
    for name, url, headers, parse in documents:
        path = arguments.directory / name
        if path.is_file() and not arguments.force:
            print(f"{path} exists")
        else:
            response = requests.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            path.write_bytes(response.content)
            print(f"Saved {path} ({len(response.content):,} bytes)")
        passages = parse(path.read_text(encoding="utf-8", errors="replace"))
        print(f"  {len(passages)} passages")


if __name__ == "__main__":
    main()
