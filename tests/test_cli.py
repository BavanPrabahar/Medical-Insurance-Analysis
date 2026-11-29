from __future__ import annotations

import pytest

from insurance_analyzer import cli
from insurance_analyzer.config import Settings

PERSON = ["--age", "30", "--sex", "male", "--bmi", "25", "--region", "southeast"]


def test_predict_arguments_are_validated():
    parser = cli.build_parser()
    args = parser.parse_args(["predict", *PERSON, "--smoker"])
    assert (args.age, args.bmi, args.smoker, args.children) == (30, 25.0, True, 0)
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["predict", "--age", "5", "--sex", "male", "--bmi", "25", "--region", "southeast"]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(["predict", *PERSON[:-1], "atlantis"])


def test_predict_without_a_trained_model_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli.Settings,
        "from_env",
        classmethod(
            lambda cls, database_url=None: Settings("postgresql://unused", models_dir=tmp_path)
        ),
    )
    assert cli.main(["predict", *PERSON]) == 1


def test_unreachable_database_fails_cleanly():
    url = "postgresql+psycopg2://nobody:secret@127.0.0.1:1/none"
    assert cli.main(["--database-url", url, "--wait", "0", "analyze"]) == 1
