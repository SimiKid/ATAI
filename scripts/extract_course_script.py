"""
Extract the chapters on AI ethics and law from the course script into the RAG data.

    python scripts/extract_course_script.py path/to/script-2026.pdf

The course script is complementary material of the RAG stage: context for questions
that neither the regulation nor the encyclical answers. Only its chapters on the topic
are kept (the part "AI and Society" and the section "Ethics and Legal Guidelines"):
with the whole book, a question on any lecture topic would count as a question for the
documents. Each page is saved with the chapter and section of the outline it belongs
to, so that an answer can say where it comes from.

Reading the PDF needs pypdf, a development dependency; the bot only reads the
extracted text.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent import config  # noqa: E402
from atai_agent.rag.documents import COURSE_SCRIPT_FILE, parse_course_script  # noqa: E402

# Outline entries whose pages are kept, with everything below them.
KEPT = ("AI and Society", "Ethics and Legal Guidelines")
# The running head of a page: "CHAPTER 12. ETHICAL AI AND LEGAL CONSIDERATIONS 354".
_RUNNING_HEAD = re.compile(r"^\s*(?:CHAPTER|APPENDIX) [^\n]*?(\d+)\s*\n")
_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")


def outline(reader: PdfReader) -> list[tuple[int, int, str]]:
    """(first page index, depth, title) of every outline entry, in reading order."""
    entries: list[tuple[int, int, str]] = []

    def walk(items, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
            else:
                title = re.sub(r"\s+", " ", item.title).strip()
                entries.append((reader.get_destination_page_number(item), depth, title))

    walk(reader.outline, 0)
    return entries


def kept_ranges(entries: list[tuple[int, int, str]], pages: int) -> list[tuple[int, int]]:
    """The page ranges of the kept entries: up to the next entry that is not below them."""
    ranges = []
    for position, (first, depth, title) in enumerate(entries):
        if not any(kept.casefold() in title.casefold() for kept in KEPT):
            continue
        end = next((page for page, other, _ in entries[position + 1 :] if other <= depth), pages)
        ranges.append((first, end))
    return ranges


def headings(entries: list[tuple[int, int, str]], page: int) -> tuple[str, str]:
    """The chapter and the section a page belongs to, by the outline."""
    path: dict[int, str] = {}
    for first, depth, title in entries:
        if first > page:
            break
        path = {level: name for level, name in path.items() if level < depth}
        path[depth] = title
    names = [path[level] for level in sorted(path)]
    # The parts ("IV AI and Society") stand above the chapters.
    chapter = names[1] if len(names) > 1 else names[0] if names else ""
    return chapter, names[-1] if names else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--directory", type=Path, default=config.RAG_DIR)
    arguments = parser.parse_args()
    reader = PdfReader(arguments.pdf)
    entries = outline(reader)
    ranges = kept_ranges(entries, len(reader.pages))
    if not ranges:
        raise SystemExit(f"None of {KEPT} is in the outline of {arguments.pdf}")
    pages = []
    for first, end in ranges:
        for index in range(first, end):
            text = reader.pages[index].extract_text() or ""
            head = _RUNNING_HEAD.match(text)
            printed = int(head[1]) if head is not None else None
            text = _HYPHEN_BREAK.sub("", text[head.end() :] if head is not None else text)
            pages.append((index, printed, text.strip()))
    # The first page of a chapter has no running head: its number follows from the
    # distance between the printed numbers and the positions of the other pages.
    offsets = [printed - index for index, printed, _ in pages if printed is not None]
    offset = statistics.mode(offsets) if offsets else 1
    lines = []
    for index, printed, text in pages:
        chapter, section = headings(entries, index)
        number = printed if printed is not None else index + offset
        lines.append({"page": number, "chapter": chapter, "section": section, "text": text})
    arguments.directory.mkdir(parents=True, exist_ok=True)
    path = arguments.directory / COURSE_SCRIPT_FILE
    content = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    path.write_text(content, encoding="utf-8")
    passages = parse_course_script(content)
    print(f"Saved {len(lines)} pages to {path}: {len(passages)} passages")


if __name__ == "__main__":
    main()
