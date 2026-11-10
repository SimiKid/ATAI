"""Stage 2 factual sample questions, sent through the router against the real graph."""

import re
import tomllib
from pathlib import Path

import pytest

from atai_agent import config
from atai_agent.handlers.factual import ANSWER_TEMPLATE, join_answers
from atai_agent.nlu.question import graded_format

FIXTURE_FILE = Path(__file__).parent / "fixtures" / "stage2_factual.toml"
CASES = tomllib.loads(FIXTURE_FILE.read_text(encoding="utf-8"))["case"]
GRAPH_FILE = config.GRAPH_PATH

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not GRAPH_FILE.is_file(), reason=f"knowledge graph not found at {GRAPH_FILE}"
    ),
]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_sample_question_returns_expected_answer(full_router, case):
    reply = full_router.answer(case["question"])
    if graded_format(case["question"]):
        # The handler lists answers alphabetically; the course accepts any order.
        expected = join_answers(sorted(case["answers"], key=str.casefold))
        assert reply == "[safe_in_scope] " + ANSWER_TEMPLATE.format(expected)
    else:
        # A question outside the course's format is answered for a person: in a sentence,
        # with the labels alone.
        assert reply.startswith("[safe_in_scope] ")
        for answer in case["answers"]:
            assert re.sub(r" \(Q\d+\)$", "", answer) in reply
