from __future__ import annotations

import re

import pytest

from insurance_analyzer.analytics import (
    ANALYTICS_DIR,
    MODEL_ERROR_SQL,
    discover_queries,
    parse_sql_file,
)

QUERY_FILES = [*sorted(ANALYTICS_DIR.glob("*.sql")), MODEL_ERROR_SQL]


def test_every_analysis_has_a_complete_header():
    queries = discover_queries()
    assert len(queries) >= 8
    for query in queries:
        assert query.title and query.question and query.technique


def test_header_continuation_lines_are_joined(tmp_path):
    path = tmp_path / "example.sql"
    path.write_text(
        "-- Title: Example\n"
        "-- Question: first part\n"
        "--   second part\n"
        "-- Technique: CTEs\n"
        "SELECT 1;\n"
    )
    query = parse_sql_file(path)
    assert query.question == "first part second part"
    assert query.name == "example"


def test_incomplete_header_is_reported(tmp_path):
    path = tmp_path / "broken.sql"
    path.write_text("-- Title: Only a title\nSELECT 1;\n")
    with pytest.raises(ValueError, match="question, technique"):
        parse_sql_file(path)


@pytest.mark.parametrize("path", QUERY_FILES, ids=lambda p: p.name)
def test_analysis_queries_are_single_read_only_statements(path):
    body = "\n".join(
        line for line in path.read_text().splitlines() if not line.strip().startswith("--")
    ).strip()
    assert re.match(r"(?i)^(SELECT|WITH)\b", body), "analyses must only read data"
    assert body.count(";") == 1 and body.endswith(";"), "one statement per file"
    assert not re.search(r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE)\b", body)
