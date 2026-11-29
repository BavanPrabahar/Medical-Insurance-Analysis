"""Discover and run the SQL analyses kept as plain ``.sql`` files under ``sql/``.

Each file starts with a comment header that the report uses::

    -- Title: Smokers vs non-smokers
    -- Question: How much more do smokers cost ...?
    --   (indented comment lines continue the previous field)
    -- Technique: ordered-set aggregates ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy.engine import Engine

from . import db
from .config import SQL_DIR

ANALYTICS_DIR = SQL_DIR / "analytics"
MODEL_ERROR_SQL = SQL_DIR / "model" / "error_by_segment.sql"

HEADER_FIELDS = ("title", "question", "technique")
_FIELD_RE = re.compile(r"^(title|question|technique)\s*:\s*(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class SqlQuery:
    path: Path
    title: str
    question: str
    technique: str
    sql: str

    @property
    def name(self) -> str:
        return self.path.stem


@dataclass(frozen=True)
class AnalysisResult:
    query: SqlQuery
    table: pd.DataFrame


def parse_sql_file(path: Path) -> SqlQuery:
    sql = path.read_text()
    fields: dict[str, str] = {}
    current: str | None = None
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped.startswith("--"):
            break
        content = stripped[2:].strip()
        match = _FIELD_RE.match(content)
        if match:
            current = match.group(1).lower()
            fields[current] = match.group(2).strip()
        elif content and current:
            fields[current] = f"{fields[current]} {content}"
        else:
            current = None
    missing = [name for name in HEADER_FIELDS if not fields.get(name)]
    if missing:
        raise ValueError(f"{path.name}: comment header is missing {', '.join(missing)}")
    return SqlQuery(path, fields["title"], fields["question"], fields["technique"], sql)


def discover_queries(directory: Path = ANALYTICS_DIR) -> list[SqlQuery]:
    return [parse_sql_file(path) for path in sorted(directory.glob("*.sql"))]


def query_by_name(name: str, directory: Path = ANALYTICS_DIR) -> SqlQuery:
    return parse_sql_file(directory / f"{name}.sql")


def run_query(engine: Engine, query: SqlQuery) -> AnalysisResult:
    return AnalysisResult(query, db.read_sql(engine, query.sql))


def run_all(engine: Engine, directory: Path = ANALYTICS_DIR) -> list[AnalysisResult]:
    return [run_query(engine, query) for query in discover_queries(directory)]
