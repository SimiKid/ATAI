"""Answer questions from a file, or interactively, with the agent's router.

Usage:
    python scripts/ask.py scripts/smoke_questions.txt
    python scripts/ask.py            # then type questions, one per line
    python scripts/ask.py --conversation scripts/recommendation_dialogues.txt

The graph is loaded once, so this is the quick way to try many questions.
Lines starting with # are printed as headings. With --conversation, the messages share
one conversation, as in a chatroom, so that follow-up questions and recommendation
dialogues can be tried; a heading starts a new conversation.
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent.conversation import Conversation  # noqa: E402
from atai_agent.router import Router  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    arguments = sys.argv[1:]
    keep_conversation = "--conversation" in arguments
    arguments = [argument for argument in arguments if argument != "--conversation"]
    router = Router()
    conversation = Conversation() if keep_conversation else None
    lines = Path(arguments[0]).read_text().splitlines() if arguments else sys.stdin
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            print(f"\n{line}")
            conversation = Conversation() if keep_conversation else None
            continue
        started = time.perf_counter()
        answer = router.answer(line, conversation)
        print(f"{line}\n  -> {answer}   [{time.perf_counter() - started:.2f}s]")


if __name__ == "__main__":
    main()
