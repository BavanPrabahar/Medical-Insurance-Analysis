"""Runtime configuration from environment variables and an optional ``.env`` file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = PROJECT_ROOT / "sql"

# Pinned to a commit and verified by checksum, so every run analyses identical bytes.
DATASET_URL = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "ff933238d9c30da179b7e3ad4b6ca938d67efc53/insurance.csv"
)
DATASET_SHA256 = "505c1cbc2e63d0363bac59501563df2530aadf4cdb9cfee226f4ef32f5468281"

# Defaults match docker-compose.yml, so `docker compose up -d db` works with no .env at all.
DB_DEFAULTS = {
    "DB_NAME": "insurance_db",
    "DB_USER": "insurance",
    "DB_PASSWORD": "insurance",
    "DB_HOST": "localhost",
    "DB_PORT": "5432",
}


def database_url_from_env(env: Mapping[str, str] | None = None) -> str:
    """Return the SQLAlchemy URL: ``DATABASE_URL`` if set, else one built from ``DB_*`` parts."""
    env = os.environ if env is None else env
    explicit = env.get("DATABASE_URL", "").strip()
    if explicit:
        # Heroku-style URLs use a scheme that SQLAlchemy no longer accepts.
        if explicit.startswith("postgres://"):
            explicit = "postgresql://" + explicit.removeprefix("postgres://")
        return explicit

    def part(name: str) -> str:
        return env.get(name) or DB_DEFAULTS[name]

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=part("DB_USER"),
        password=part("DB_PASSWORD"),
        host=part("DB_HOST"),
        port=int(part("DB_PORT")),
        database=part("DB_NAME"),
    )
    # render_as_string escapes characters such as "@" or "/" in the password.
    return url.render_as_string(hide_password=False)


@dataclass(frozen=True)
class Settings:
    """Where the pipeline reads and writes; every path can be overridden (tests do)."""

    database_url: str
    data_dir: Path = PROJECT_ROOT / "data"
    reports_dir: Path = PROJECT_ROOT / "reports"
    models_dir: Path = PROJECT_ROOT / "models"
    random_state: int = 42

    @property
    def csv_path(self) -> Path:
        return self.data_dir / "insurance.csv"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def report_path(self) -> Path:
        return self.reports_dir / "REPORT.md"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "insurance_model.joblib"

    @classmethod
    def from_env(cls, database_url: str | None = None) -> Settings:
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(database_url=database_url or database_url_from_env())
