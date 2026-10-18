"""Answer questions from a file, or interactively, with the agent's router.

Usage:
    python scripts/ask.py scripts/smoke_questions.txt
    python scripts/ask.py            # then type questions, one per line

The graph is loaded once, so this is the quick way to try many questions.
Lines starting with # are printed as headings.
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent.router import Router  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    router = Router()
    lines = Path(sys.argv[1]).read_text().splitlines() if len(sys.argv) > 1 else sys.stdin
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            print(f"\n{line}")
            continue
        started = time.perf_counter()
        answer = router.answer(line)
        print(f"{line}\n  -> {answer}   [{time.perf_counter() - started:.2f}s]")


if __name__ == "__main__":
    main()
