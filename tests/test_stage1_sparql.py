"""Stage 1 sample queries from the course, sent through the router against the real graph."""

import tomllib
from pathlib import Path

import pytest

from atai_agent import config

FIXTURE_FILE = Path(__file__).parent / "fixtures" / "stage1_sparql.toml"
CASES = tomllib.loads(FIXTURE_FILE.read_text(encoding="utf-8"))["case"]
GRAPH_FILE = config.GRAPH_PATH

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not GRAPH_FILE.is_file(), reason=f"knowledge graph not found at {GRAPH_FILE}"
    ),
]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_sample_query_returns_expected_answer(full_router, case):
    reply = full_router.answer(case["query"]).removeprefix("[safe_in_scope] ")
    # SPARQL does not define a result order without ORDER BY.
    assert sorted(reply.splitlines()) == sorted(case["expected"])
