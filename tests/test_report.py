from __future__ import annotations

from pathlib import Path

import pandas as pd

from insurance_analyzer.analytics import AnalysisResult, SqlQuery
from insurance_analyzer.report import humanize, markdown_table, render_report


def test_humanize_column_names():
    assert humanize("pct_of_total_charges") == "% of total charges"
    assert humanize("non_smoker_mean") == "Non-smoker mean"
    assert humanize("usd_per_bmi_point") == "USD per BMI point"
    assert humanize("policyholder_id") == "Policyholder ID"
    assert humanize("test_r2") == "Test R²"


def test_markdown_table_formats_and_aligns():
    df = pd.DataFrame(
        {
            "segment": ["a|b", "c"],
            "count": [1234, 5],
            "mean": [8434.2, 32050.23],
            "flag": [True, False],
            "policyholder_id": [1203, 7],
            "delta": [float("nan"), -0.00001],
        }
    )
    lines = markdown_table(df).splitlines()
    assert lines[0] == "| Segment | Count | Mean | Flag | Policyholder ID | Delta |"
    assert lines[1] == "| --- | ---: | ---: | --- | ---: | ---: |"
    assert lines[2] == "| a\\|b | 1,234 | 8,434.20 | yes | 1203 | n/a |"
    assert lines[3] == "| c | 5 | 32,050.23 | no | 7 | 0 |"


def test_markdown_table_custom_labels():
    table = markdown_table(pd.DataFrame({"cv_rmse": [1.5]}), labels={"cv_rmse": "CV RMSE"})
    assert table.splitlines()[0] == "| CV RMSE |"


def test_report_without_a_model_points_to_train(tmp_path: Path):
    query = SqlQuery(
        path=tmp_path / "sql" / "01_example.sql",
        title="Example",
        question="What?",
        technique="CTEs",
        sql="SELECT 1;",
    )
    text = render_report(
        audit=None,
        analyses=[AnalysisResult(query, pd.DataFrame({"policyholders": [1337]}))],
        model_run=None,
        model_error=None,
        figures={},
        analysis_figures={},
        report_dir=tmp_path / "reports",
    )
    assert "### 1. Example" in text
    assert "[`01_example.sql`](../sql/01_example.sql)" in text
    assert "| 1,337 |" in text
    assert "No model has been trained yet" in text
    assert text.endswith("\n")
