"""Pipeline stages.

Each stage reads its inputs from PostgreSQL and writes its outputs back to it (or to
files under ``reports/`` and ``models/``), so every stage can also run on its own.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy.engine import Engine

from . import analytics, data, db, model, plots, report
from .config import Settings

log = logging.getLogger(__name__)

# Figures that illustrate a specific SQL analysis appear right below its table.
ANALYSIS_FIGURES = {
    "02_bmi_smoker_interaction": "bmi_smoker_means",
    "07_cost_concentration": "cost_concentration",
}
FIGURE_NAMES = (
    "charges_vs_age",
    "charges_vs_bmi",
    "bmi_smoker_means",
    "cost_concentration",
    "feature_importance",
    "predicted_vs_actual",
)


def load(settings: Settings, engine: Engine) -> data.DataQualityReport:
    path = data.ensure_dataset(settings.csv_path)
    clean, quality = data.validate_and_clean(data.read_raw(path))
    audit = {
        "source_file": path.name,
        "source_sha256": data.sha256_of(path),
        "source_rows": quality.source_rows,
        "duplicates_removed": quality.duplicates_removed,
        "checks": quality.checks,
    }
    db.load_policyholders(engine, clean, audit)
    return quality


def analyze(engine: Engine) -> list[analytics.AnalysisResult]:
    db.require_loaded(engine)
    return analytics.run_all(engine)


def train(
    settings: Settings, engine: Engine, *, fast: bool = False
) -> tuple[model.TrainingResult, int]:
    db.require_loaded(engine)
    result = model.train_and_evaluate(
        db.fetch_policyholders(engine), random_state=settings.random_state, fast=fast
    )
    model.save_model(result, settings.model_path)
    run_id = db.record_model_run(
        engine, result.best_name, result.params, result.metrics(), result.test_predictions
    )
    return result, run_id


def render_figures(settings: Settings, engine: Engine) -> dict[str, Path]:
    db.require_loaded(engine)
    out = settings.figures_dir
    people = db.fetch_policyholders(engine, ["age", "bmi", "charges", "smoker"])
    interaction = analytics.run_query(engine, analytics.query_by_name("02_bmi_smoker_interaction"))
    concentration = analytics.run_query(engine, analytics.query_by_name("07_cost_concentration"))
    figures = {
        "charges_vs_age": plots.plot_charges_vs(
            people,
            "age",
            out / "charges_vs_age.png",
            title="Medical charges by age",
            subtitle="Each dot is one policyholder",
            xlabel="Age (years)",
        ),
        "charges_vs_bmi": plots.plot_charges_vs(
            people,
            "bmi",
            out / "charges_vs_bmi.png",
            title="Medical charges by BMI",
            subtitle="Each dot is one policyholder",
            xlabel="Body mass index",
            reference=(30.0, "BMI 30: obesity threshold"),
        ),
        "bmi_smoker_means": plots.plot_bmi_smoker_means(
            interaction.table, out / "bmi_smoker_means.png"
        ),
        "cost_concentration": plots.plot_cost_concentration(
            concentration.table, out / "cost_concentration.png"
        ),
    }
    run = db.latest_model_run(engine)
    if run:
        predictions = db.read_sql(
            engine,
            "SELECT charges, predicted_charges, smoker FROM insurance.latest_test_predictions",
        )
        figures["predicted_vs_actual"] = plots.plot_predicted_vs_actual(
            predictions, run["model_name"], out / "predicted_vs_actual.png"
        )
        figures["feature_importance"] = plots.plot_feature_importance(
            pd.DataFrame(run["metrics"]["permutation_importance"]),
            out / "feature_importance.png",
        )
    log.info("Wrote %d figures to %s", len(figures), out)
    return figures


def write_report(
    settings: Settings, engine: Engine, figures: dict[str, Path] | None = None
) -> Path:
    db.require_loaded(engine)
    if figures is None:  # report run on its own: use whatever figures are already on disk
        figures = {
            name: settings.figures_dir / f"{name}.png"
            for name in FIGURE_NAMES
            if (settings.figures_dir / f"{name}.png").exists()
        }
    run = db.latest_model_run(engine)
    model_error = (
        analytics.run_query(engine, analytics.parse_sql_file(analytics.MODEL_ERROR_SQL))
        if run
        else None
    )
    content = report.render_report(
        audit=db.latest_load_audit(engine),
        analyses=analytics.run_all(engine),
        model_run=run,
        model_error=model_error,
        figures=figures,
        analysis_figures=ANALYSIS_FIGURES,
        report_dir=settings.reports_dir,
    )
    settings.report_path.parent.mkdir(parents=True, exist_ok=True)
    settings.report_path.write_text(content)
    log.info("Wrote %s", settings.report_path)
    return settings.report_path
