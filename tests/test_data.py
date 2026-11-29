from __future__ import annotations

import hashlib
import io
import urllib.request

import pandas as pd
import pytest

from insurance_analyzer.data import (
    COLUMNS,
    DataValidationError,
    ensure_dataset,
    validate_and_clean,
)


def test_valid_data_passes_with_normalised_types(raw_df):
    clean, report = validate_and_clean(raw_df)
    assert list(clean.columns) == COLUMNS
    assert (report.source_rows, report.duplicates_removed, report.clean_rows) == (400, 0, 400)
    assert clean["smoker"].dtype == bool
    assert clean["age"].dtype == "int64"
    assert clean["charges"].dtype == "float64"
    assert "no duplicate rows" in report.checks


def test_exact_duplicates_are_removed_and_counted(raw_df):
    doubled = pd.concat([raw_df, raw_df.iloc[:3]], ignore_index=True)
    clean, report = validate_and_clean(doubled)
    assert len(clean) == len(raw_df)
    assert report.duplicates_removed == 3
    assert "3 exact duplicate rows removed" in report.checks


def test_category_spelling_is_normalised(raw_df):
    messy = raw_df.copy()
    messy.loc[0, "smoker"] = " YES "
    messy.loc[1, "smoker"] = "No"
    messy.loc[2, "region"] = "SouthEast"
    clean, _ = validate_and_clean(messy)
    assert bool(clean.loc[0, "smoker"]) is True
    assert bool(clean.loc[1, "smoker"]) is False
    assert clean.loc[2, "region"] == "southeast"


def _set_first(df: pd.DataFrame, column: str, value) -> pd.DataFrame:
    out = df.copy()
    out[column] = out[column].astype(object)
    out.loc[0, column] = value
    return out


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.drop(columns="bmi"), "missing columns"),
        (lambda df: _set_first(df, "age", None), "missing values"),
        (lambda df: _set_first(df, "region", "atlantis"), "unexpected region"),
        (lambda df: _set_first(df, "sex", "unknown"), "unexpected sex"),
        (lambda df: _set_first(df, "age", 7), "age outside"),
        (lambda df: _set_first(df, "charges", -10.0), "charges outside"),
        (lambda df: _set_first(df, "children", 1.5), "whole number"),
        (lambda df: _set_first(df, "bmi", "heavy"), "not numeric"),
    ],
    ids=[
        "missing-column",
        "null",
        "bad-region",
        "bad-sex",
        "age-range",
        "negative-charges",
        "fractional-children",
        "non-numeric-bmi",
    ],
)
def test_invalid_data_is_rejected(raw_df, mutate, message):
    with pytest.raises(DataValidationError, match=message):
        validate_and_clean(mutate(raw_df))


def test_existing_file_is_used_without_downloading(tmp_path, monkeypatch):
    path = tmp_path / "insurance.csv"
    path.write_text("age\n30\n")

    def no_download(*_args, **_kwargs):
        raise AssertionError("must not download when the file exists")

    monkeypatch.setattr(urllib.request, "urlopen", no_download)
    assert ensure_dataset(path) == path


def test_download_with_wrong_checksum_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"tampered"))
    target = tmp_path / "insurance.csv"
    with pytest.raises(DataValidationError, match="sha256"):
        ensure_dataset(target)
    assert not target.exists()


def test_download_with_matching_checksum_is_saved(tmp_path, monkeypatch):
    payload = b"age,sex\n30,male\n"
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(payload))
    target = tmp_path / "nested" / "insurance.csv"
    ensure_dataset(target, sha256=hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload
