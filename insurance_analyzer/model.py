"""Compare regression models with cross-validation, evaluate the winner and persist it."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
    add_engineered_features,
    prepare_features,
)

log = logging.getLogger(__name__)

INTERPRETABLE_MODEL = "linear_interactions"


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    estimator: Any
    engineered: bool = False


def candidates(random_state: int, fast: bool = False) -> list[Candidate]:
    """The models compared on every run. ``fast`` shrinks the ensembles for tests."""
    n_forest, n_boost = (60, 80) if fast else (400, 300)
    return [
        Candidate("mean_baseline", "Always predicts the training mean", DummyRegressor()),
        Candidate("linear", "Linear regression on the raw features", LinearRegression()),
        Candidate(
            INTERPRETABLE_MODEL,
            "Linear regression + age squared, obesity flag, smoker x obesity",
            LinearRegression(),
            engineered=True,
        ),
        Candidate(
            "random_forest",
            f"Random forest, {n_forest} trees, min 5 samples per leaf",
            RandomForestRegressor(
                n_estimators=n_forest, min_samples_leaf=5, n_jobs=-1, random_state=random_state
            ),
        ),
        Candidate(
            "gradient_boosting",
            f"Gradient boosting, {n_boost} trees of depth 3, learning rate 0.05",
            GradientBoostingRegressor(
                n_estimators=n_boost, max_depth=3, learning_rate=0.05, random_state=random_state
            ),
        ),
    ]


def build_pipeline(estimator: Any, engineered: bool = False) -> Pipeline:
    """Feature engineering + one-hot encoding + model, so raw rows go in and dollars come out."""
    numeric = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineered else [])
    encoder = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            ("categorical", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    steps: list[tuple[str, Any]] = []
    if engineered:
        steps.append(("engineer", FunctionTransformer(add_engineered_features)))
    steps += [("encode", encoder), ("model", estimator)]
    return Pipeline(steps)


def _rmse(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _json_safe_params(estimator: Any) -> dict[str, Any]:
    return {
        key: value
        for key, value in estimator.get_params().items()
        if value is None or isinstance(value, (str, int, float, bool))
    }


@dataclass
class TrainingResult:
    best_name: str
    pipeline: Pipeline
    comparison: pd.DataFrame
    importance: pd.DataFrame
    coefficients: pd.DataFrame
    intercept: float
    test_predictions: pd.DataFrame
    n_train: int
    n_test: int
    cv_folds: int

    @property
    def test_metrics(self) -> dict[str, float]:
        row = self.comparison.set_index("model").loc[self.best_name]
        return {key: float(row[f"test_{key}"]) for key in ("r2", "mae", "rmse")}

    @property
    def params(self) -> dict[str, Any]:
        return _json_safe_params(self.pipeline.named_steps["model"])

    def metrics(self) -> dict[str, Any]:
        """Everything the report needs, as JSON-serialisable values (stored as JSONB)."""
        return {
            "selection": f"lowest {self.cv_folds}-fold cross-validated RMSE on the training split",
            "n_train": self.n_train,
            "n_test": self.n_test,
            "cv_folds": self.cv_folds,
            "test": self.test_metrics,
            "comparison": self.comparison.to_dict(orient="records"),
            "permutation_importance": self.importance.to_dict(orient="records"),
            "interpretable_model": INTERPRETABLE_MODEL,
            "linear_coefficients": self.coefficients.to_dict(orient="records"),
            "linear_intercept": self.intercept,
        }


def train_and_evaluate(
    df: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.2,
    cv_folds: int = 5,
    fast: bool = False,
) -> TrainingResult:
    """Compare candidates by cross-validation on the training split; score them on the test split.

    The split is stratified by smoking status, the dominant cost driver, so both halves
    see the same smoker share. Selection uses only cross-validation scores; the test
    split is never used to choose a model.
    """
    features = prepare_features(df)
    target = df[TARGET].astype(float)
    ids = df["policyholder_id"] if "policyholder_id" in df else pd.Series(np.arange(len(df)))
    x_train, x_test, y_train, y_test, _, id_test = train_test_split(
        features,
        target,
        ids,
        test_size=test_size,
        random_state=random_state,
        stratify=features["smoker"],
    )
    folds = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rows, fitted = [], {}
    for candidate in candidates(random_state, fast):
        pipeline = build_pipeline(candidate.estimator, candidate.engineered)
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=folds,
            scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        )
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        fitted[candidate.name] = pipeline
        rows.append(
            {
                "model": candidate.name,
                "description": candidate.description,
                "cv_rmse": float(-scores["test_rmse"].mean()),
                "cv_rmse_std": float(scores["test_rmse"].std()),
                "cv_r2": float(scores["test_r2"].mean()),
                "test_r2": float(r2_score(y_test, predicted)),
                "test_mae": float(mean_absolute_error(y_test, predicted)),
                "test_rmse": _rmse(y_test, predicted),
            }
        )
        log.info(
            "%-20s CV RMSE %9.2f   test R2 %.3f",
            candidate.name,
            rows[-1]["cv_rmse"],
            rows[-1]["test_r2"],
        )

    comparison = pd.DataFrame(rows)
    best_name = str(comparison.loc[comparison["cv_rmse"].idxmin(), "model"])
    best = fitted[best_name]

    permutation = permutation_importance(
        best,
        x_test,
        y_test,
        scoring="r2",
        n_repeats=10 if fast else 30,
        random_state=random_state,
    )
    importance = pd.DataFrame(
        {
            "feature": list(x_test.columns),
            "importance": permutation.importances_mean,
            "std": permutation.importances_std,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    interpretable = fitted[INTERPRETABLE_MODEL]
    coefficients = pd.DataFrame(
        {
            "feature": list(interpretable.named_steps["encode"].get_feature_names_out()),
            "coefficient": interpretable.named_steps["model"].coef_,
        }
    )
    coefficients = coefficients.reindex(
        coefficients["coefficient"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    test_predictions = pd.DataFrame(
        {
            "policyholder_id": np.asarray(id_test),
            "actual": np.asarray(y_test),
            "predicted": best.predict(x_test),
        }
    )
    return TrainingResult(
        best_name=best_name,
        pipeline=best,
        comparison=comparison,
        importance=importance,
        coefficients=coefficients,
        intercept=float(interpretable.named_steps["model"].intercept_),
        test_predictions=test_predictions,
        n_train=len(x_train),
        n_test=len(x_test),
        cv_folds=cv_folds,
    )


def save_model(result: TrainingResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": result.pipeline,
        "model_name": result.best_name,
        "features": RAW_FEATURES,
        "test_metrics": result.test_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, path)
    return path


def load_model(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"no saved model at {path}; run `python -m insurance_analyzer train` first"
        )
    return joblib.load(path)


def predict(bundle: dict[str, Any], rows: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict(prepare_features(rows))
