"""Integration tests against a real PostgreSQL (skipped unless TEST_DATABASE_URL is set)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import psycopg2
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from insurance_analyzer import analytics, db, pipeline
from insurance_analyzer.config import DATASET_SHA256

pytestmark = pytest.mark.integration

ROWS = 1337  # 1,338 source rows minus one exact duplicate


def test_load_creates_rows_with_database_derived_columns(engine, loaded):
    assert (loaded.source_rows, loaded.duplicates_removed, loaded.clean_rows) == (1338, 1, ROWS)
    df = db.fetch_policyholders(engine, ["bmi", "bmi_category", "age", "age_band"])
    assert len(df) == ROWS
    expected_bmi = pd.cut(
        df["bmi"],
        [0, 18.5, 25, 30, np.inf],
        right=False,
        labels=["underweight", "normal", "overweight", "obese"],
    ).astype(str)
    assert (df["bmi_category"] == expected_bmi).all()
    expected_age = pd.cut(
        df["age"],
        [0, 25, 35, 45, 55, np.inf],
        right=False,
        labels=["18-24", "25-34", "35-44", "45-54", "55+"],
    ).astype(str)
    assert (df["age_band"] == expected_age).all()


def test_load_audit_records_lineage(engine, loaded):
    audit = db.latest_load_audit(engine)
    assert (audit["source_rows"], audit["duplicates_removed"], audit["loaded_rows"]) == (
        1338,
        1,
        ROWS,
    )
    assert audit["source_sha256"] == DATASET_SHA256
    assert "1 exact duplicate row removed" in audit["checks"]


def test_check_constraints_reject_invalid_rows(engine, loaded):
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO insurance.policyholders "
                "(age, sex, bmi, children, smoker, region, charges) "
                "VALUES (5, 'male', 25, 0, false, 'southeast', 1000)"
            )
        )


def test_failed_load_rolls_back_and_keeps_previous_data(engine, loaded):
    bad = pd.DataFrame(
        [
            {
                "age": 5,
                "sex": "male",
                "bmi": 25.0,
                "children": 0,
                "smoker": False,
                "region": "southeast",
                "charges": 1000.0,
            }
        ]
    )
    audit = {
        "source_file": "bad.csv",
        "source_sha256": "0" * 64,
        "source_rows": 1,
        "duplicates_removed": 0,
        "checks": [],
    }
    with pytest.raises(psycopg2.IntegrityError):
        db.load_policyholders(engine, bad, audit)
    # The DROP SCHEMA ... CASCADE inside the failed transaction was rolled back too.
    assert len(db.fetch_policyholders(engine, ["policyholder_id"])) == ROWS
    assert db.latest_load_audit(engine)["source_file"] == "insurance.csv"


def test_every_analysis_runs_and_is_internally_consistent(engine, loaded):
    results = {result.query.name: result.table for result in pipeline.analyze(engine)}
    assert len(results) == len(analytics.discover_queries())
    assert all(len(table) > 0 for table in results.values())

    smoker = results["01_smoker_impact"]
    assert smoker["policyholders"].sum() == ROWS
    assert smoker["pct_of_policyholders"].sum() == pytest.approx(100, abs=0.2)

    deciles = results["07_cost_concentration"]
    assert len(deciles) == 10
    assert deciles["cumulative_pct"].iloc[-1] == pytest.approx(100)

    rollup = results["06_region_smoker_rollup"]
    grand_total = rollup[rollup["region"] == "all regions"]
    assert grand_total["policyholders"].tolist() == [ROWS]

    assert len(results["08_top_cost_per_region"]) == 12


def test_sql_results_match_an_independent_pandas_computation(engine, loaded):
    people = db.fetch_policyholders(engine)
    smokers = people[people["smoker"]]
    non_smokers = people[~people["smoker"]]

    impact = analytics.run_query(engine, analytics.query_by_name("01_smoker_impact")).table
    impact = impact.set_index("smoker_status")
    assert impact.loc["smoker", "mean_charges"] == pytest.approx(
        smokers["charges"].mean(), abs=0.01
    )
    assert impact.loc["non-smoker", "median_charges"] == pytest.approx(
        non_smokers["charges"].median(), abs=0.01
    )

    slopes = analytics.run_query(engine, analytics.query_by_name("04_cost_driver_slopes")).table
    slopes = slopes.set_index("smoker_status")
    expected_slope = np.polyfit(smokers["bmi"], smokers["charges"], 1)[0]
    assert slopes.loc["smoker", "usd_per_bmi_point"] == pytest.approx(expected_slope, abs=0.01)
    assert slopes.loc["all", "age_correlation"] == pytest.approx(
        people["age"].corr(people["charges"]), abs=0.001
    )


def test_training_stores_the_run_and_the_report_renders(settings, engine, loaded):
    result, run_id = pipeline.train(settings, engine, fast=True)
    assert settings.model_path.exists()

    run = db.latest_model_run(engine)
    assert (run["run_id"], run["model_name"]) == (run_id, result.best_name)
    assert run["metrics"]["test"]["r2"] > 0.8

    errors = analytics.run_query(engine, analytics.parse_sql_file(analytics.MODEL_ERROR_SQL)).table
    overall = errors[errors["smoker_status"] == "all"].iloc[0]
    assert overall["test_rows"] == result.n_test
    # Predictions are stored rounded to cents, so MAE agrees to within a few cents.
    assert overall["mae"] == pytest.approx(result.test_metrics["mae"], abs=0.05)

    figures = pipeline.render_figures(settings, engine)
    assert set(figures) == set(pipeline.FIGURE_NAMES)
    assert all(path.stat().st_size > 10_000 for path in figures.values())

    report = pipeline.write_report(settings, engine, figures).read_text()
    assert "## Predictive model" in report
    assert f"**Selected: `{result.best_name}`**" in report
    assert "nan" not in re.findall(r"[a-z]+", report.lower())
