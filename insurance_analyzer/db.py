"""PostgreSQL access: connections, the atomic rebuild-and-load, and query helpers."""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import OperationalError

from .config import SQL_DIR

log = logging.getLogger(__name__)

LOAD_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
COPY_SQL = f"COPY insurance.policyholders ({', '.join(LOAD_COLUMNS)}) FROM STDIN WITH (FORMAT csv)"


class DatabaseUnavailableError(RuntimeError):
    """PostgreSQL could not be reached."""


class PipelineStateError(RuntimeError):
    """A stage was run before the stage it depends on (e.g. ``train`` before ``load``)."""


def make_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def redact(url: str | URL) -> str:
    """The URL with its password masked, safe to print or log."""
    return make_url(url).render_as_string(hide_password=True)


def wait_for_database(engine: Engine, timeout_s: float = 10.0) -> None:
    """Block until PostgreSQL accepts connections, or raise after ``timeout_s`` seconds."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except OperationalError as exc:
            if time.monotonic() >= deadline:
                reason = str(exc.orig).strip().splitlines()[0] if exc.orig else str(exc)
                raise DatabaseUnavailableError(
                    f"could not connect to {redact(engine.url)}: {reason}"
                ) from exc
            time.sleep(1.0)


@contextmanager
def raw_cursor(engine: Engine) -> Iterator[Any]:
    """A psycopg2 cursor inside one transaction: commit on success, roll back on any error."""
    connection = engine.raw_connection()
    try:
        cursor = connection.cursor()
        try:
            yield cursor
        finally:
            cursor.close()
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def load_policyholders(engine: Engine, df: pd.DataFrame, audit: dict[str, Any]) -> int:
    """Rebuild the ``insurance`` schema and bulk-load ``df`` with COPY, in one transaction.

    PostgreSQL DDL is transactional: if anything fails (say a CHECK constraint rejects
    a row) the rollback restores the previous schema and data untouched.
    """
    buffer = io.StringIO()
    df[LOAD_COLUMNS].to_csv(buffer, index=False, header=False)
    buffer.seek(0)
    with raw_cursor(engine) as cur:
        cur.execute((SQL_DIR / "schema.sql").read_text())
        cur.copy_expert(COPY_SQL, buffer)
        cur.execute("SELECT count(*) FROM insurance.policyholders")
        loaded = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO insurance.load_audit
                (source_file, source_sha256, source_rows, duplicates_removed, loaded_rows, checks)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                audit["source_file"],
                audit["source_sha256"],
                audit["source_rows"],
                audit["duplicates_removed"],
                loaded,
                json.dumps(audit["checks"]),
            ),
        )
    log.info("Loaded %d rows into insurance.policyholders", loaded)
    return loaded


def read_sql(engine: Engine, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run one query and return the result as a DataFrame, with NUMERIC columns as floats."""
    with engine.connect() as conn:
        df = pd.read_sql_query(text(sql), conn, params=params)
    for column in df.select_dtypes(include="object").columns:
        non_null = df[column].dropna()
        if len(non_null) and all(isinstance(value, Decimal) for value in non_null):
            df[column] = df[column].astype(float)
    return df


def is_loaded(engine: Engine) -> bool:
    with engine.connect() as conn:
        return bool(
            conn.execute(text("SELECT to_regclass('insurance.policyholders') IS NOT NULL")).scalar()
        )


def require_loaded(engine: Engine) -> None:
    if not is_loaded(engine):
        raise PipelineStateError(
            "the insurance schema does not exist yet; run `python -m insurance_analyzer load` first"
        )


def fetch_policyholders(engine: Engine, columns: Sequence[str] | None = None) -> pd.DataFrame:
    selected = ", ".join(columns) if columns else "policyholder_id, " + ", ".join(LOAD_COLUMNS)
    df = read_sql(
        engine, f"SELECT {selected} FROM insurance.policyholders ORDER BY policyholder_id"
    )
    for column in ("bmi", "charges"):
        if column in df:
            df[column] = df[column].astype(float)
    return df


def latest_load_audit(engine: Engine) -> dict[str, Any] | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM insurance.load_audit ORDER BY loaded_at DESC LIMIT 1"))
            .mappings()
            .first()
        )
    return dict(row) if row else None


def latest_model_run(engine: Engine) -> dict[str, Any] | None:
    """The most recent model run that has stored predictions, or ``None``."""
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    """
                SELECT run_id, model_name, trained_at, params, metrics
                FROM insurance.model_runs
                WHERE run_id = (SELECT max(run_id) FROM insurance.model_predictions)
                """
                )
            )
            .mappings()
            .first()
        )
    return dict(row) if row else None


def record_model_run(
    engine: Engine,
    model_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
) -> int:
    """Store a run (params and metrics as JSONB) plus its held-out predictions."""
    with engine.begin() as conn:
        run_id = conn.execute(
            text(
                """
                INSERT INTO insurance.model_runs (model_name, params, metrics)
                VALUES (:model_name, CAST(:params AS jsonb), CAST(:metrics AS jsonb))
                RETURNING run_id
                """
            ),
            {
                "model_name": model_name,
                "params": json.dumps(params),
                "metrics": json.dumps(metrics),
            },
        ).scalar_one()
        conn.execute(
            text(
                """
                INSERT INTO insurance.model_predictions (run_id, policyholder_id, predicted_charges)
                VALUES (:run_id, :policyholder_id, :predicted_charges)
                """
            ),
            [
                {
                    "run_id": run_id,
                    "policyholder_id": int(row.policyholder_id),
                    "predicted_charges": round(float(row.predicted), 2),
                }
                for row in predictions.itertuples(index=False)
            ],
        )
    log.info("Stored model run %d (%s) with %d predictions", run_id, model_name, len(predictions))
    return run_id
