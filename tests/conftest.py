from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from insurance_analyzer import db, pipeline
from insurance_analyzer.config import PROJECT_ROOT, Settings
from insurance_analyzer.data import validate_and_clean


def make_raw(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic raw rows shaped like the real data, with a known smoker x obesity effect."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 65, n)
    bmi = rng.normal(30.5, 6.0, n).clip(16, 53).round(2)
    children = rng.integers(0, 6, n)
    smoker = rng.random(n) < 0.25
    charges = (
        2_000
        + 260 * age
        + 400 * children
        + 13_000 * smoker
        + 20_000 * (smoker & (bmi >= 30))
        + rng.normal(0, 1_500, n)
    ).clip(1_100, None)
    return pd.DataFrame(
        {
            "age": age,
            "sex": rng.choice(["female", "male"], n),
            "bmi": bmi,
            "children": children,
            "smoker": np.where(smoker, "yes", "no"),
            "region": rng.choice(["northeast", "northwest", "southeast", "southwest"], n),
            "charges": charges.round(2),
        }
    )


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    clean, _ = validate_and_clean(make_raw())
    clean.insert(0, "policyholder_id", np.arange(1, len(clean) + 1))
    return clean


# ----------------------------------------------------------------- PostgreSQL integration
# These fixtures rebuild the `insurance` schema in TEST_DATABASE_URL: point it at a
# disposable database, never at one whose pipeline results you want to keep.


@pytest.fixture(scope="session")
def engine():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping PostgreSQL integration tests")
    engine = db.make_engine(url)
    db.wait_for_database(engine, timeout_s=15)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def settings(engine, tmp_path_factory) -> Settings:
    artifacts = tmp_path_factory.mktemp("artifacts")
    return Settings(
        database_url=engine.url.render_as_string(hide_password=False),
        data_dir=PROJECT_ROOT / "data",
        reports_dir=artifacts / "reports",
        models_dir=artifacts / "models",
    )


@pytest.fixture(scope="session")
def loaded(settings, engine):
    return pipeline.load(settings, engine)
