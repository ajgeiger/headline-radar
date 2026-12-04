"""Prove that the standard topic model entry point writes a job run log record."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_PATH = REPO_ROOT / "models" / "run_topic_model.py"


def load_entry():
    """Load models/run_topic_model.py without importing models/__init__.py, which pulls in torch."""
    if "run_topic_model_entry" in sys.modules:
        return sys.modules["run_topic_model_entry"]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location("run_topic_model_entry", ENTRY_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["run_topic_model_entry"] = module
    spec.loader.exec_module(module)
    return module


class FakeSuccessfulPipeline:
    """A stand-in that finishes the fit with no work."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def run(self) -> None:
        return None


class FakeFailingPipeline:
    """A stand-in that raises during the fit."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def run(self) -> None:
        raise RuntimeError("fit exploded")


def write_watermark(path: Path, mark: str) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE watermarks (source_key TEXT, high_water_mark TEXT, updated_at TEXT)")
        connection.execute(
            "INSERT INTO watermarks VALUES (?, ?, ?)",
            ("gdelt", mark, mark),
        )
        connection.commit()
    finally:
        connection.close()


def whole_run(run_log: Path) -> dict:
    rows = json.loads(run_log.read_text(encoding="utf-8"))["runs"]
    return next(row for row in rows if row["step"] is None)


def test_a_successful_fit_writes_a_success_record(tmp_path, monkeypatch):
    entry = load_entry()
    database = tmp_path / "headline_radar.db"
    write_watermark(database, "2026-12-03T08:45:00Z")
    run_log = tmp_path / "job_health" / "job_runs.json"
    monkeypatch.setattr(entry, "build_pipeline", lambda **kwargs: FakeSuccessfulPipeline(**kwargs))

    entry.main(
        [
            "--database",
            str(database),
            "--run-log",
            str(run_log),
            "--trigger",
            "manual",
            "--output-folder",
            str(tmp_path / "outputs"),
            "--model-folder",
            str(tmp_path / "model"),
        ]
    )

    record = whole_run(run_log)
    print("SAMPLE_SUCCESS_RECORD=" + json.dumps(record, indent=2))
    assert record["job_name"] == "topic_model_fit"
    assert record["project"] == "news_topics"
    assert record["status"] == "success"
    assert record["exit_code"] == 0
    assert record["trigger"] == "manual"
    assert record["expected_interval_hours"] == 744
    assert record["data_max_date"] == "2026-12-03"
    assert record["as_of_date"] == "2026-12-03T08:45:00Z"
    assert record["message"] is None
    assert run_log.is_file()


def test_a_raising_fit_writes_a_failed_record(tmp_path, monkeypatch):
    entry = load_entry()
    database = tmp_path / "headline_radar.db"
    write_watermark(database, "2026-12-03T08:45:00Z")
    run_log = tmp_path / "job_health" / "job_runs.json"
    monkeypatch.setattr(entry, "build_pipeline", lambda **kwargs: FakeFailingPipeline(**kwargs))

    with pytest.raises(RuntimeError, match="fit exploded"):
        entry.main(
            [
                "--database",
                str(database),
                "--run-log",
                str(run_log),
                "--trigger",
                "scheduled",
                "--output-folder",
                str(tmp_path / "outputs"),
                "--model-folder",
                str(tmp_path / "model"),
            ]
        )

    record = whole_run(run_log)
    print("SAMPLE_FAILED_RECORD=" + json.dumps(record, indent=2))
    assert record["job_name"] == "topic_model_fit"
    assert record["status"] == "failed"
    assert record["exit_code"] == 1
    assert record["trigger"] == "scheduled"
    assert record["expected_interval_hours"] == 744
    assert record["message"] == "fit exploded"
