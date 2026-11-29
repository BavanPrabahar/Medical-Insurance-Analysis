"""Command-line interface: ``python -m insurance_analyzer <command>``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence

import pandas as pd
from sqlalchemy.engine import Engine

from . import __version__, db, model, pipeline
from .config import Settings
from .data import BOUNDS, CATEGORIES, DataValidationError

log = logging.getLogger("insurance_analyzer")


def _bounded(kind: Callable[[str], float], column: str) -> Callable[[str], float]:
    low, high = BOUNDS[column]

    def parse(text: str) -> float:
        try:
            value = kind(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid {column}: {text!r}") from exc
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{column} must be between {low} and {high}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m insurance_analyzer",
        description="PostgreSQL-backed analysis and prediction of medical insurance charges.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--database-url", help="SQLAlchemy URL; overrides DATABASE_URL and the DB_* variables"
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=10.0,
        metavar="SECONDS",
        help="how long to wait for PostgreSQL to accept connections (default: 10)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands.add_parser("load", help="download (if needed), validate and bulk-load the dataset")
    commands.add_parser("analyze", help="run the SQL analyses and print the results")
    commands.add_parser("train", help="compare models, save the best, store its test predictions")
    commands.add_parser("plots", help="render the figures into reports/figures")
    commands.add_parser("report", help="write reports/REPORT.md")
    commands.add_parser("all", help="load, analyze, train, plots and report in one go")
    predict = commands.add_parser("predict", help="predict charges for one person (saved model)")
    predict.add_argument("--age", type=_bounded(int, "age"), required=True)
    predict.add_argument("--sex", choices=sorted(CATEGORIES["sex"]), required=True)
    predict.add_argument("--bmi", type=_bounded(float, "bmi"), required=True)
    predict.add_argument("--children", type=_bounded(int, "children"), default=0)
    predict.add_argument(
        "--smoker", action=argparse.BooleanOptionalAction, default=False, help="default: no"
    )
    predict.add_argument("--region", choices=sorted(CATEGORIES["region"]), required=True)
    return parser


# --------------------------------------------------------------------------- commands


def _load(settings: Settings, engine: Engine) -> None:
    quality = pipeline.load(settings, engine)
    log.info("Validation: %s", "; ".join(quality.checks))


def _analyze(settings: Settings, engine: Engine) -> None:
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        for result in pipeline.analyze(engine):
            query = result.query
            print(f"\n== {query.title}  [{query.path.name}]\n   {query.question}\n", flush=True)
            print(result.table.to_string(index=False), flush=True)
    print(flush=True)


def _train(settings: Settings, engine: Engine) -> None:
    result, run_id = pipeline.train(settings, engine)
    columns = ["model", "cv_rmse", "cv_r2", "test_r2", "test_mae", "test_rmse"]
    with pd.option_context("display.width", 160, "display.float_format", "{:,.3f}".format):
        print("\n" + result.comparison[columns].to_string(index=False) + "\n", flush=True)
    metrics = result.test_metrics
    log.info(
        "Selected %s (run %d): test R2 %.3f, MAE %.0f, RMSE %.0f. Saved to %s",
        result.best_name,
        run_id,
        metrics["r2"],
        metrics["mae"],
        metrics["rmse"],
        settings.model_path,
    )


def _plots(settings: Settings, engine: Engine) -> None:
    pipeline.render_figures(settings, engine)


def _report(settings: Settings, engine: Engine) -> None:
    pipeline.write_report(settings, engine)


def _all(settings: Settings, engine: Engine) -> None:
    _load(settings, engine)
    _analyze(settings, engine)
    _train(settings, engine)
    figures = pipeline.render_figures(settings, engine)
    pipeline.write_report(settings, engine, figures)


COMMANDS: dict[str, Callable[[Settings, Engine], None]] = {
    "load": _load,
    "analyze": _analyze,
    "train": _train,
    "plots": _plots,
    "report": _report,
    "all": _all,
}


def _predict(settings: Settings, args: argparse.Namespace) -> None:
    bundle = model.load_model(settings.model_path)
    person = pd.DataFrame(
        [
            {
                "age": args.age,
                "sex": args.sex,
                "bmi": args.bmi,
                "children": args.children,
                "smoker": args.smoker,
                "region": args.region,
            }
        ]
    )
    value = float(model.predict(bundle, person)[0])
    print(f"Predicted charges: ${value:,.0f}")
    print(
        f"Model: {bundle['model_name']} (trained {bundle['trained_at']}); "
        f"typical error on held-out data: ${bundle['test_metrics']['mae']:,.0f} (MAE)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )
    settings = Settings.from_env(args.database_url)
    try:
        if args.command == "predict":
            _predict(settings, args)
            return 0
        engine = db.make_engine(settings.database_url)
        try:
            db.wait_for_database(engine, timeout_s=args.wait)
            log.info("Connected to %s", db.redact(settings.database_url))
            COMMANDS[args.command](settings, engine)
        finally:
            engine.dispose()
    except db.DatabaseUnavailableError as exc:
        log.error("%s", exc)
        log.error("Start PostgreSQL (e.g. `docker compose up -d db`) or fix .env / DATABASE_URL.")
        return 1
    except (db.PipelineStateError, DataValidationError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    return 0
