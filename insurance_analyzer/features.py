"""Model inputs, shared by training and prediction so the two can never drift apart."""

from __future__ import annotations

import pandas as pd

RAW_FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC_FEATURES = ["age", "bmi", "children", "smoker"]  # smoker is encoded as 0/1
CATEGORICAL_FEATURES = ["sex", "region"]
ENGINEERED_FEATURES = ["age_squared", "obese", "smoker_x_obese"]
TARGET = "charges"
OBESITY_BMI = 30.0


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the raw model inputs in a fixed order, with ``smoker`` as an integer flag."""
    missing = [column for column in RAW_FEATURES if column not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    features = df[RAW_FEATURES].copy()
    features["smoker"] = features["smoker"].astype(bool).astype(int)
    return features


def add_engineered_features(features: pd.DataFrame) -> pd.DataFrame:
    """Domain features for the linear model.

    Costs accelerate with age (``age_squared``), and obesity changes costs mainly for
    smokers, which a linear model can only capture through an explicit interaction.
    """
    out = features.copy()
    obese = (out["bmi"] >= OBESITY_BMI).astype(int)
    out["age_squared"] = out["age"] ** 2
    out["obese"] = obese
    out["smoker_x_obese"] = out["smoker"] * obese
    return out
