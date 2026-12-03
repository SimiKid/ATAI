"""
Run the test cases of an evaluation through the bot, room by room, and write a log.

    python scripts/run_test_cases.py test_cases.txt
    python scripts/run_test_cases.py test_cases.txt --output logs/test_cases.md

Each line of the file is a message. A line starting with # starts a new chatroom, and
its text titles the room in the log; messages before the first heading share a room.
The router and the models are loaded as the bot loads them (the profile of this
machine, ATAI_TAGS), and every model is in use before the first message, so the
replies are those the bot gives in Speakeasy once it has started. The log gives the
reply to each message and the seconds it took, and at the top the commit, the profile
and the models, so that a rerun can be compared with it.
"""

import argparse
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent import config  # noqa: E402
from atai_agent.conversation import Conversation  # noqa: E402
from atai_agent.llm import load_language_model  # noqa: E402
from atai_agent.llm.profile import choose_profile  # noqa: E402
from atai_agent.rag.loader import load_rag_models  # noqa: E402
from atai_agent.router import Router  # noqa: E402


def read_rooms(path: Path) -> list[tuple[str, list[str]]]:
    """The rooms of a test file: a title and the messages sent in it, in order."""
    rooms: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            rooms.append((line.lstrip("#").strip() or f"Room {len(rooms) + 1}", []))
        elif line:
            if not rooms:
                rooms.append(("Room 1", []))
            rooms[-1][1].append(line)
    return rooms


def version() -> str:
    try:
        return subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_router() -> Router:
    """The router with every model the bot would load, loaded before it answers."""
    router = Router(tag_style=config.TAG_STYLE)
    model = load_language_model()
    if model is not None:
        router.use_language_model(model)
    if router.rag is not None:
        load_rag_models(router.rag, share_chat_model=router.use_small_talk_model).join()
    return router


def quoted(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("cases", type=Path, help="test cases, one message per line")
    parser.add_argument("--output", type=Path, help="log file (default: logs/<cases>.md)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    output = arguments.output or config.LOG_DIR / f"{arguments.cases.stem}.md"

    rooms = read_rooms(arguments.cases)
    router = build_router()
    profile = choose_profile()
    lines = [
        f"# Test cases: {arguments.cases.name}",
        "",
        f"- Run: {datetime.now().isoformat(timespec='seconds')}",
        f"- Version: {version()}",
        f"- Profile: {profile.name} ({profile.reason})",
        f"- Guardrail model: {config.LLM_MODEL if config.LLM_ENABLED else 'none'}",
        f"- RAG answers and small talk: {profile.chat_model or config.LLM_MODEL}",
        f"- Tags: {config.TAG_STYLE}",
    ]
    seconds = []
    for title, messages in rooms:
        lines += ["", f"## {title}"]
        conversation = Conversation()
        for message in messages:
            started = time.perf_counter()
            reply = router.answer(message, conversation)
            seconds.append(time.perf_counter() - started)
            lines += ["", f"**User:** {message}", "", f"**Bot** ({seconds[-1]:.1f} s):", ""]
            lines.append(quoted(reply))
            print(f"{message}\n  -> {reply}   [{seconds[-1]:.1f}s]", flush=True)
    if seconds:
        ordered = sorted(seconds)
        lines += [
            "",
            f"{len(seconds)} messages in {len(rooms)} rooms; seconds per reply: median "
            f"{ordered[len(ordered) // 2]:.1f}, max {ordered[-1]:.1f}.",
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nLog written to {output}")


if __name__ == "__main__":
    main()
