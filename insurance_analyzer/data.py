"""Acquire, validate and clean the raw insurance dataset."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import DATASET_SHA256, DATASET_URL

log = logging.getLogger(__name__)

COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
CATEGORIES = {
    "sex": {"female", "male"},
    "smoker": {"yes", "no"},
    "region": {"northeast", "northwest", "southeast", "southwest"},
}
# Inclusive plausibility bounds. Values outside them are data errors, not outliers.
# Keep in sync with the CHECK constraints in sql/schema.sql.
BOUNDS = {
    "age": (18, 100),
    "bmi": (10, 80),
    "children": (0, 20),
    "charges": (0.01, 1_000_000),
}
INTEGER_COLUMNS = {"age", "children"}


class DataValidationError(ValueError):
    """The raw data violates the expected schema or value domains."""


@dataclass
class DataQualityReport:
    source_rows: int
    duplicates_removed: int
    clean_rows: int
    checks: list[str] = field(default_factory=list)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dataset(
    path: Path,
    url: str = DATASET_URL,
    sha256: str | None = DATASET_SHA256,
    timeout: float = 30.0,
) -> Path:
    """Return ``path``, downloading the pinned dataset first if the file does not exist."""
    if path.exists():
        if sha256 and sha256_of(path) != sha256:
            log.warning(
                "%s differs from the pinned dataset (sha256 mismatch); using it as-is", path
            )
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = response.read()
    actual = hashlib.sha256(payload).hexdigest()
    if sha256 and actual != sha256:
        raise DataValidationError(
            f"downloaded file has sha256 {actual}, expected {sha256}; refusing to use it"
        )
    # Write atomically so an interrupted download never leaves a truncated CSV behind.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, path)
    return path


def read_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def validate_and_clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Check schema, domains and ranges, normalise types and drop exact duplicate rows.

    Raises ``DataValidationError`` on anything that would make the analysis wrong.
    """
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    df = raw[COLUMNS].copy()

    null_counts = df.isna().sum()
    if null_counts.any():
        raise DataValidationError(f"missing values: {null_counts[null_counts > 0].to_dict()}")

    for column, allowed in CATEGORIES.items():
        df[column] = df[column].astype(str).str.strip().str.lower()
        unexpected = sorted(set(df[column]) - allowed)
        if unexpected:
            raise DataValidationError(f"unexpected {column} values: {unexpected}")

    for column, (low, high) in BOUNDS.items():
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any():
            raise DataValidationError(
                f"{column} is not numeric in {_plural(int(values.isna().sum()), 'row')}"
            )
        if column in INTEGER_COLUMNS and not (values % 1 == 0).all():
            raise DataValidationError(f"{column} must be a whole number")
        outside = ~values.between(low, high)
        if outside.any():
            raise DataValidationError(
                f"{_plural(int(outside.sum()), 'row')} with {column} outside [{low}, {high}]"
            )
        df[column] = values.astype("int64" if column in INTEGER_COLUMNS else "float64")

    df["smoker"] = df["smoker"].map({"yes": True, "no": False}).astype(bool)

    source_rows = len(df)
    df = df.drop_duplicates(ignore_index=True)
    removed = source_rows - len(df)

    checks = [
        f"all {len(COLUMNS)} expected columns present",
        "no missing values",
        "sex, smoker and region values within their expected domains",
        "age, BMI, children and charges within plausible bounds",
        f"{_plural(removed, 'exact duplicate row')} removed" if removed else "no duplicate rows",
    ]
    return df, DataQualityReport(source_rows, removed, len(df), checks)
