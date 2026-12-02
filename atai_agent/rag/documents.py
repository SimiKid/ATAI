"""
The documents of the RAG stage, cut into passages that can be cited.

The course names two documents: the EU Artificial Intelligence Act (the regular
document) and the encyclical Magnifica Humanitas (the special document, used when the
regulation does not answer). An answer has to name where it comes from ("Regulation,
Article 6(3)", "Magnifica Humanitas, paragraph 178"), so the passages follow the
numbering of the documents instead of a fixed number of words: one passage per
paragraph of an article, per recital, per point of an annex and per numbered paragraph
of the encyclical. A long paragraph is cut at its points ("Article 5(1)(a)"), each
with the sentence that introduces them, and what is still long is cut into overlapping
windows that keep the citation.

Both documents are read from the HTML files that scripts/fetch_rag_documents.py saves.

The course script is complementary material: its chapters on AI ethics and law, as
scripts/extract_course_script.py saves them, are cut into windows of the same size and
cited by section and page.
"""

import html
import json
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

AI_ACT_FILE = "ai_act.html"
ENCYCLICAL_FILE = "magnifica_humanitas.html"
COURSE_SCRIPT_FILE = "course_script.jsonl"

# A passage longer than this is cut at its points, and then into windows.
MAX_WORDS = 220
WINDOW_WORDS = 180
WINDOW_OVERLAP = 40


class Source(StrEnum):
    """The documents, in the order the course gives them."""

    REGULATION = "Regulation"
    ENCYCLICAL = "Magnifica Humanitas"
    SCRIPT = "Course script"


@dataclass(frozen=True)
class Passage:
    """A piece of a document with the citation the course answers use."""

    source: Source
    # "Article 6(3)", "Recital 12", "Annex III, point 1", "paragraph 178".
    place: str
    # The title of the article, annex or chapter: context for the retrieval.
    heading: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}, {self.place}"


def load_passages(directory: Path) -> list[Passage]:
    """The passages of the documents found in ``directory``; a missing one is logged."""
    passages: list[Passage] = []
    documents = (
        (AI_ACT_FILE, parse_ai_act, "fetch_rag_documents.py"),
        (ENCYCLICAL_FILE, parse_encyclical, "fetch_rag_documents.py"),
        (COURSE_SCRIPT_FILE, parse_course_script, "extract_course_script.py"),
    )
    for name, parse, script in documents:
        path = directory / name
        if not path.is_file():
            # The course script is optional: the two documents answer without it.
            log = logger.info if name == COURSE_SCRIPT_FILE else logger.error
            log("RAG document %s is missing (scripts/%s)", path, script)
            continue
        found = parse(path.read_text(encoding="utf-8", errors="replace"))
        logger.info("Read %d passages from %s", len(found), name)
        passages.extend(found)
    return passages


_TAG = re.compile(r"<[^>]+>")
# Tags inside a line of text: taking them out must not split a word ("<b>R</b>esponsibility").
_INLINE_TAG = re.compile(r"</?(?:a|b|i|u|em|strong|span|font|sup|sub)\b[^>]*>", re.IGNORECASE)
# An exponent of the regulation: "10^25" floating point operations.
_SUPERSCRIPT = re.compile(r'<span class="oj-super">\s*(\d+)\s*</span>')
_SPACE = re.compile(r"\s+")
_SCRIPT = re.compile(r"(?is)<(script|style)\b.*?</\1>")
# Marks the number of a point, which the regulation sets in the first cell of a table
# row: "(a)", "(12)", "1.".
_POINT_START, _POINT_END = "\x01", "\x02"
_POINT_CELL = re.compile(
    r'<td valign="top"\s*>\s*<p class="oj-normal">\s*(\(\w{1,5}\)|\d{1,3}\.)\s*</p>\s*</td>'
)
_POINT = re.compile(f"{_POINT_START}(.*?){_POINT_END}")
# A reference to a footnote of the Official Journal: "(<a ...>12</a>)".
_NOTE_TAG = re.compile(r'(?s)\(?<a [^>]*class="[^"]*oj-note-tag[^"]*".*?</a>\)?')


def _plain(markup: str) -> str:
    """The text of a piece of HTML on one line, the numbers of its points marked."""
    markup = _POINT_CELL.sub(rf"{_POINT_START}\1{_POINT_END}", markup)
    markup = _INLINE_TAG.sub("", _SUPERSCRIPT.sub(r"^\1", markup))
    text = html.unescape(_TAG.sub(" ", markup)).replace("\xa0", " ")
    text = _SPACE.sub(" ", text).strip()
    return re.sub(r" ([,;.:)])", r"\1", text)


def _without_marks(text: str) -> str:
    return _SPACE.sub(" ", _POINT.sub(r"\1", text)).strip()


def _kind(number: str) -> str:
    """The numbering a point belongs to: "(1)", "1." or "(a)"."""
    if number.endswith("."):
        return "number"
    return "digit" if number.strip("()").isdigit() else "letter"


def _points(text: str) -> tuple[str, list[tuple[str, str]]]:
    """
    The words before the first point, and the points of the outer numbering with their
    numbers. Points inside a point ("(i)" under "(a)") stay in its text.

    "(i)" is a letter after "(h)" and a roman numeral anywhere else, and the same holds
    for "(v)" and "(x)".
    """
    marks = list(_POINT.finditer(text))
    if not marks:
        return _without_marks(text), []
    kind = _kind(marks[0][1])
    outer = []
    previous = None
    for mark in marks:
        number = mark[1]
        if _kind(number) != kind:
            continue
        letter = number.strip("()")
        if kind == "letter":
            if len(letter) != 1 and not (previous and len(previous) == 2):
                continue
            if letter in "ivx" and previous is not None and ord(previous[-1]) + 1 != ord(letter):
                continue
            if previous is None and letter != "a":
                continue
        previous = letter
        outer.append(mark)
    if not outer:
        return _without_marks(text), []
    points = []
    for mark, following in zip(outer, [*outer[1:], None], strict=True):
        end = following.start() if following is not None else len(text)
        points.append((mark[1], _without_marks(text[mark.end() : end])))
    return _without_marks(text[: outer[0].start()]), points


def _windows(words: list[str]) -> list[str]:
    if len(words) <= MAX_WORDS:
        return [" ".join(words)]
    step = WINDOW_WORDS - WINDOW_OVERLAP
    return [
        " ".join(words[start : start + WINDOW_WORDS])
        for start in range(0, max(len(words) - WINDOW_OVERLAP, 1), step)
    ]


def _passages(
    source: Source, place: str, heading: str, text: str, point: str = "{place}{number}"
) -> list[Passage]:
    """
    One passage for a short text; for a long one, a passage per point, each with the
    words that introduce the points, and windows of what is still long.
    """
    whole = _without_marks(text)
    if not whole:
        return []
    if len(whole.split()) <= MAX_WORDS:
        return [Passage(source, place, heading, whole)]
    intro, points = _points(text)
    if len(points) < 2:
        return [Passage(source, place, heading, part) for part in _windows(whole.split())]
    # A long introduction is a passage of its own; a short one goes with every point.
    passages = []
    if len(intro.split()) > MAX_WORDS // 2:
        passages.extend(Passage(source, place, heading, part) for part in _windows(intro.split()))
        intro = ""
    for number, body in points:
        cited = point.format(place=place, number=number.rstrip("."))
        words = f"{intro} {number} {body}".split()
        passages.extend(Passage(source, cited, heading, part) for part in _windows(words))
    return passages


_ARTICLE = re.compile(r'<div class="eli-subdivision" id="art_(\d+)">')
_RECITAL = re.compile(r'<div class="eli-subdivision" id="rct_(\d+)">')
_ANNEX = re.compile(r'<div class="eli-container" id="anx_([IVX]+)">')
_ARTICLE_TITLE = re.compile(r'(?s)<p class="oj-sti-art">(.*?)</p>')
_ARTICLE_NUMBER = re.compile(r'(?s)<p [^>]*class="oj-ti-art">.*?</p>')
_PARAGRAPH = re.compile(r'<div id="(\d{3})\.(\d{3})">')
_ANNEX_TITLES = re.compile(r'(?s)<p class="oj-doc-ti"[^>]*>(.*?)</p>')
_CHAPTER = re.compile(r'<div id="cpt_[IVX]+">')
# After the last article: the closing formula with the signatures, then the annexes.
_DOCUMENT_END = re.compile(r'<div class="eli-subdivision" id="fnp_1">|<hr class="oj-doc-sep"\s*/>')
# The footnotes of the Official Journal, set below the text they belong to.
_NOTES = re.compile(r'(?s)<p class="oj-note">.*?</p>')
_LEADING_NUMBER = re.compile(r"^\d+\.\s+")


def parse_ai_act(markup: str) -> list[Passage]:
    """The recitals, the paragraphs of the articles and the points of the annexes."""
    markup = _NOTES.sub(" ", _NOTE_TAG.sub(" ", _SCRIPT.sub(" ", markup)))
    passages: list[Passage] = []
    recitals = list(_RECITAL.finditer(markup))
    articles = list(_ARTICLE.finditer(markup))
    annexes = list(_ANNEX.finditer(markup))
    enacting = articles[0].start() if articles else len(markup)
    for recital, following in zip(recitals, [*recitals[1:], None], strict=True):
        end = following.start() if following is not None else enacting
        text = _plain(markup[recital.end() : end])
        # The number of the recital is its first point.
        text = _POINT.sub("", text, count=1)
        passages.extend(
            _passages(Source.REGULATION, f"Recital {recital[1]}", "Recitals", text.strip())
        )
    for article, following in zip(articles, [*articles[1:], None], strict=True):
        end = following.start() if following is not None else len(markup)
        body = markup[article.end() : end]
        # The article ends where the next chapter or the annexes begin.
        for stop in (_CHAPTER, _DOCUMENT_END):
            found = stop.search(body)
            if found is not None:
                body = body[: found.start()]
        passages.extend(_article(article[1], body))
    for annex, following in zip(annexes, [*annexes[1:], None], strict=True):
        end = following.start() if following is not None else len(markup)
        body = markup[annex.end() : end]
        titles = [_without_marks(_plain(title)) for title in _ANNEX_TITLES.findall(body)]
        heading = titles[1] if len(titles) > 1 else ""
        text = _plain(_ANNEX_TITLES.sub(" ", body))
        passages.extend(
            _passages(
                Source.REGULATION,
                f"Annex {annex[1]}",
                heading,
                text,
                point="{place}, point {number}",
            )
        )
    return passages


def _article(number: str, body: str) -> list[Passage]:
    title = _ARTICLE_TITLE.search(body)
    heading = _without_marks(_plain(title[1])) if title is not None else ""
    body = _ARTICLE_NUMBER.sub(" ", _ARTICLE_TITLE.sub(" ", body, count=1), count=1)
    paragraphs = list(_PARAGRAPH.finditer(body))
    place = f"Article {int(number)}"
    if not paragraphs:
        return _passages(Source.REGULATION, place, heading, _plain(body))
    passages = []
    for paragraph, following in zip(paragraphs, [*paragraphs[1:], None], strict=True):
        end = following.start() if following is not None else len(body)
        text = _LEADING_NUMBER.sub("", _plain(body[paragraph.end() : end]))
        passages.extend(
            _passages(Source.REGULATION, f"{place}({int(paragraph[2])})", heading, text)
        )
    return passages


_BLOCK = re.compile(r"(?s)<p\b[^>]*>(.*?)</p>")
_FOOTNOTE_REFERENCE = re.compile(r'(?s)<a [^>]*name="_ftnref\d+"[^>]*>.*?</a>')
_FOOTNOTES = re.compile(r'<a [^>]*name="_ftn1"')
_NUMBERED = re.compile(r"^(\d{1,3})\.\s+(.*)$", re.DOTALL)
_HEADING = re.compile(r'(?s)^\s*<b>\s*(?:<a name="[^"]*">\s*</a>\s*)?(.*?)</b>\s*$')


def parse_encyclical(markup: str) -> list[Passage]:
    """
    The numbered paragraphs of the encyclical, each under the heading of its chapter.

    Only a paragraph that carries the next number starts a passage, so a sentence that
    begins with a number does not; text without a number (a quotation set apart)
    belongs to the paragraph before it. The footnotes at the end are left out.
    """
    markup = _SCRIPT.sub(" ", markup)
    end = _FOOTNOTES.search(markup)
    if end is not None:
        markup = markup[: end.start()]
    passages: list[Passage] = []
    heading = ""
    number = 0
    text: list[str] = []

    def close() -> None:
        if number and text:
            passages.extend(
                _passages(Source.ENCYCLICAL, f"paragraph {number}", heading_of_text, " ".join(text))
            )

    heading_of_text = ""
    for block in _BLOCK.finditer(markup):
        inner = _FOOTNOTE_REFERENCE.sub(" ", block[1])
        plain = _without_marks(_plain(inner))
        if not plain:
            continue
        numbered = _NUMBERED.match(plain)
        if numbered is not None and int(numbered[1]) == number + 1:
            close()
            number += 1
            text = [numbered[2]]
            heading_of_text = heading
        elif _HEADING.match(inner) is not None and len(plain.split()) <= 20:
            # A chapter or section title, set in bold: context for what follows.
            heading = plain
        elif number:
            text.append(plain)
    close()
    return passages


_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def parse_course_script(lines: str) -> list[Passage]:
    """
    The extracted pages of the course script as windows of words, section by section.

    A window may run over a page break, as the text does; it is cited by the page it
    starts on: "Course script, Ethics in AI, p. 354".
    """
    sections: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for line in lines.splitlines():
        if not line.strip():
            continue
        page = json.loads(line)
        words = _SPACE.sub(" ", page["text"]).split()
        key = (page.get("chapter", ""), page.get("section", ""))
        sections.setdefault(key, []).extend((page["page"], word) for word in words)
    passages = []
    step = WINDOW_WORDS - WINDOW_OVERLAP
    for (chapter, section), words in sections.items():
        heading = section if section == chapter or not chapter else f"{chapter}: {section}"
        for start in range(0, max(len(words) - WINDOW_OVERLAP, 1), step):
            window = words[start : start + WINDOW_WORDS]
            place = f"{section or chapter}, p. {window[0][0]}"
            text = " ".join(word for _, word in window)
            passages.append(Passage(Source.SCRIPT, place, heading, text))
    return passages
