from __future__ import annotations

from sqlalchemy.engine import make_url

from insurance_analyzer.config import database_url_from_env


def test_database_url_takes_precedence_over_parts():
    env = {"DATABASE_URL": "postgresql://u:p@host/db", "DB_USER": "ignored"}
    assert database_url_from_env(env) == "postgresql://u:p@host/db"


def test_heroku_style_scheme_is_normalised():
    assert database_url_from_env({"DATABASE_URL": "postgres://u:p@h/db"}) == "postgresql://u:p@h/db"


def test_url_from_parts_escapes_special_characters():
    env = {
        "DB_USER": "analyst",
        "DB_PASSWORD": "p@ss/w:rd#1",
        "DB_HOST": "db.internal",
        "DB_PORT": "6543",
        "DB_NAME": "insurance",
    }
    url = make_url(database_url_from_env(env))
    assert url.drivername == "postgresql+psycopg2"
    assert url.password == "p@ss/w:rd#1"
    assert (url.username, url.host, url.port, url.database) == (
        "analyst",
        "db.internal",
        6543,
        "insurance",
    )


def test_defaults_match_docker_compose():
    url = make_url(database_url_from_env({}))
    assert (url.username, url.password, url.host, url.port, url.database) == (
        "insurance",
        "insurance",
        "localhost",
        5432,
        "insurance_db",
    )
