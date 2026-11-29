from __future__ import annotations

import json

import pandas as pd
import pytest

from insurance_analyzer.features import RAW_FEATURES, add_engineered_features, prepare_features
from insurance_analyzer.model import load_model, predict, save_model, train_and_evaluate


@pytest.fixture(scope="module")
def trained(clean_df):
    return train_and_evaluate(clean_df, fast=True)


def test_engineered_features():
    features = pd.DataFrame({"age": [20, 40], "bmi": [29.9, 30.0], "smoker": [1, 1]})
    out = add_engineered_features(features)
    assert out["age_squared"].tolist() == [400, 1600]
    assert out["obese"].tolist() == [0, 1]
    assert out["smoker_x_obese"].tolist() == [0, 1]


def test_prepare_features_fixes_order_and_encodes_smoker(clean_df):
    features = prepare_features(clean_df)
    assert list(features.columns) == RAW_FEATURES
    assert set(features["smoker"].unique()) <= {0, 1}


def test_prepare_features_reports_missing_columns():
    with pytest.raises(KeyError, match="bmi"):
        prepare_features(pd.DataFrame({"age": [30]}))


def test_model_is_selected_by_cross_validation(trained):
    comparison = trained.comparison.set_index("model")
    assert trained.best_name == comparison["cv_rmse"].idxmin()
    assert comparison.loc["mean_baseline", "test_r2"] < 0.05
    assert trained.test_metrics["r2"] > 0.85


def test_interpretable_model_recovers_the_interaction(trained):
    coefficients = trained.coefficients.set_index("feature")["coefficient"]
    # The synthetic data adds exactly 20,000 for smokers with BMI >= 30.
    assert coefficients["smoker_x_obese"] == pytest.approx(20_000, rel=0.15)


def test_outputs_are_complete_and_json_serialisable(trained):
    assert len(trained.test_predictions) == trained.n_test
    assert trained.n_train + trained.n_test == 400
    assert set(trained.importance["feature"]) == set(RAW_FEATURES)
    json.dumps(trained.metrics())
    json.dumps(trained.params)


def test_saved_model_round_trip(trained, tmp_path):
    bundle = load_model(save_model(trained, tmp_path / "model.joblib"))
    people = pd.DataFrame(
        [
            {
                "age": 45,
                "sex": "male",
                "bmi": 35.0,
                "children": 1,
                "smoker": True,
                "region": "southeast",
            },
            {
                "age": 45,
                "sex": "male",
                "bmi": 35.0,
                "children": 1,
                "smoker": False,
                "region": "southeast",
            },
        ]
    )
    smoker, non_smoker = predict(bundle, people)
    assert smoker > non_smoker + 20_000


def test_loading_a_missing_model_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        load_model(tmp_path / "missing.joblib")
