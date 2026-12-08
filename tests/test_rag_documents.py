"""Tests for cutting the RAG documents into passages that can be cited."""

import json

from atai_agent.rag.documents import (
    MAX_WORDS,
    WINDOW_WORDS,
    Source,
    load_passages,
    parse_ai_act,
    parse_course_script,
    parse_encyclical,
)


def cell(number: str, text: str) -> str:
    return (
        '<table><tbody><tr><td valign="top"  ><p class="oj-normal">'
        f'{number}</p></td><td valign="top"  ><p class="oj-normal">{text}</p></td></tr>'
        "</tbody></table>"
    )


def article(number: int, title: str, body: str) -> str:
    return (
        f'<div class="eli-subdivision" id="art_{number}">'
        f'<p id="x" class="oj-ti-art">Article {number}</p>'
        f'<div class="eli-title" id="art_{number}.tit_1"><p class="oj-sti-art">{title}</p></div>'
        f"{body}</div>"
    )


def paragraph(article_number: int, number: int, body: str) -> str:
    return f'<div id="{article_number:03d}.{number:03d}">{body}</div>'


LONG = " ".join(["word"] * MAX_WORDS)
AI_ACT = (
    '<div class="eli-subdivision" id="rct_1">'
    + cell("(1)", "The purpose of this Regulation is to improve the internal market.")
    + "</div>"
    + article(
        3,
        "Definitions",
        '<p class="oj-normal">The following definitions apply:</p>'
        + cell("(1)", f"‘AI system’ means a machine-based system; {LONG}")
        + cell("(2)", "‘risk’ means the combination of probability and severity of harm;"),
    )
    + '<div id="cpt_II"><p class="oj-ti-section-1">CHAPTER II</p>'
    + article(
        5,
        "Prohibited AI practices",
        paragraph(
            5,
            1,
            '<p class="oj-normal">1.   The following AI practices shall be prohibited:</p>'
            + cell("(a)", f"subliminal techniques {LONG}")
            + cell(
                "(b)",
                "exploiting vulnerabilities"
                + cell("(i)", "of age")
                + cell("(ii)", "of disability"),
            ),
        )
        + paragraph(
            5,
            2,
            '<p class="oj-normal">2.   Use is limited to 10'
            '<span class="oj-super">25</span> operations.</p>',
        ),
    )
    + "</div>"
    + '<hr class="oj-doc-sep"/><div class="eli-container" id="anx_III">'
    '<p class="oj-doc-ti">ANNEX III</p><p class="oj-doc-ti">High-risk AI systems</p>'
    + cell("1.", f"Biometrics {LONG}")
    + cell("2.", "Critical infrastructure")
    + "</div>"
)


def by_place(passages):
    places = {}
    for passage in passages:
        places.setdefault(passage.place, []).append(passage)
    return places


def test_a_paragraph_of_an_article_is_one_passage_with_its_citation():
    places = by_place(parse_ai_act(AI_ACT))
    (passage,) = places["Article 5(2)"]
    assert passage.citation == "Regulation, Article 5(2)"
    assert passage.heading == "Prohibited AI practices"
    # The number of the paragraph is not part of its text, and an exponent stays one.
    assert passage.text == "Use is limited to 10^25 operations."


def test_a_long_paragraph_is_cut_at_its_points_with_the_introduction():
    places = by_place(parse_ai_act(AI_ACT))
    assert "Article 5(1)" not in places
    first = places["Article 5(1)(a)"][0]
    assert first.text.startswith("The following AI practices shall be prohibited: (a) subliminal")
    # Points inside a point stay with it.
    (second,) = places["Article 5(1)(b)"]
    assert second.text.endswith("(b) exploiting vulnerabilities (i) of age (ii) of disability")


def test_definitions_are_cited_by_their_number():
    places = by_place(parse_ai_act(AI_ACT))
    (risk,) = places["Article 3(2)"]
    assert risk.text.startswith("The following definitions apply: (2) ‘risk’ means")


def test_a_passage_is_never_longer_than_the_limit():
    passages = parse_ai_act(AI_ACT)
    assert max(len(passage.text.split()) for passage in passages) <= MAX_WORDS
    # A long point becomes several windows with the same citation.
    assert len(by_place(passages)["Article 3(1)"]) > 1


def test_recitals_and_annexes():
    places = by_place(parse_ai_act(AI_ACT))
    (recital,) = places["Recital 1"]
    assert recital.text == "The purpose of this Regulation is to improve the internal market."
    (point,) = places["Annex III, point 2"]
    assert point.heading == "High-risk AI systems"
    assert point.text == "2. Critical infrastructure"


ENCYCLICAL = """
<p class="MsoNormal"><b><a href="#X">CONTENTS</a></b></p>
<p class="MsoNormal"><b><a name="INTRODUCTION_"></a>INTRODUCTION</b></p>
<p class="MsoNormal">1. Humanity faces a choice.<a name="_ftnref1" href="#_ftn1">[1]</a> Ours.</p>
<p class="MsoNormal"><i>A quotation set apart.</i></p>
<p class="MsoNormal"><b><a name="Peace"></a><b>R</b>emaining human</b></p>
<p class="MsoNormal">2. Data are the new &ldquo;rare earths&rdquo;. 3. is not a paragraph.</p>
<p class="MsoNormal">7. Out of order, so part of paragraph 2.</p>
<p class="MsoNormal"><a name="_ftn1" href="#_ftnref1">[1]</a> A footnote.</p>
"""


def test_the_numbered_paragraphs_of_the_encyclical():
    first, second = parse_encyclical(ENCYCLICAL)
    assert first.citation == "Magnifica Humanitas, paragraph 1"
    assert first.source is Source.ENCYCLICAL
    assert first.heading == "INTRODUCTION"
    # Without the footnote reference, with the quotation that follows it.
    assert first.text == "Humanity faces a choice. Ours. A quotation set apart."
    assert second.place == "paragraph 2"
    assert second.heading == "Remaining human"
    assert second.text.endswith("7. Out of order, so part of paragraph 2.")
    assert "footnote" not in second.text


def page(number: int, section: str, text: str) -> str:
    chapter = "Ethical AI and Legal Considerations"
    return json.dumps({"page": number, "chapter": chapter, "section": section, "text": text})


def test_the_pages_of_the_course_script_by_section():
    lines = "\n".join(
        [
            page(365, "Ethics in AI", "Ethics asks which rules\npeople consider good."),
            page(366, "Ethics in AI", "It differs between cultures."),
            page(379, "Legal Considerations of AI", "The law binds everyone."),
        ]
    )
    ethics, law = parse_course_script(lines)
    assert ethics.source is Source.SCRIPT
    assert ethics.citation == "Course script, Ethics in AI, p. 365"
    assert ethics.heading == "Ethical AI and Legal Considerations: Ethics in AI"
    # The text runs over the page break.
    assert (
        ethics.text == "Ethics asks which rules people consider good. It differs between cultures."
    )
    assert law.citation == "Course script, Legal Considerations of AI, p. 379"


def test_a_long_section_of_the_script_is_cited_by_the_page_a_window_starts_on():
    words = " ".join(f"w{number}" for number in range(WINDOW_WORDS))
    lines = "\n".join(page(number, "Fairness in AI", words) for number in (385, 386))
    passages = parse_course_script(lines)
    assert len(passages) > 2
    assert all(len(passage.text.split()) <= WINDOW_WORDS for passage in passages)
    assert passages[0].place == "Fairness in AI, p. 385"
    assert passages[-1].place == "Fairness in AI, p. 386"


def test_the_course_script_is_optional(tmp_path, caplog):
    with caplog.at_level("ERROR"):
        assert load_passages(tmp_path) == []
    assert "course_script.jsonl" not in caplog.text
    assert "ai_act.html" in caplog.text
