"""Rebuild job run rows from the load_runs table that the news loaders already fill."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from utils.jobs.JobRunRecord import JobRunRecord


class LoadRunExporter:
    """Turn load_runs rows into whole runs and steps.

    The loaders write one load_runs row per source. Rows that start within group_minutes of
    each other came from the same load_news call, so they become one whole run with one step
    per source. This backfills history from runs made before the run log existed.
    """

    PROJECT = "news_topics"
    JOB_NAME = "news_load"

    def __init__(self, database_path: Path, expected_interval_hours: int = 72, group_minutes: int = 15) -> None:
        self.database_path = Path(database_path)
        self.expected_interval_hours = expected_interval_hours
        self.group_minutes = group_minutes

    def records(self) -> list[JobRunRecord]:
        """All whole runs and steps, oldest run first, with the stale check applied."""
        groups = self._groups(self._rows())
        records: list[JobRunRecord] = []
        previous_mark = None
        for group in groups:
            whole, steps = self._build(group, previous_mark)
            records.extend([whole, *steps])
            if whole.status in ("success", "stale"):
                previous_mark = whole.as_of_date or previous_mark
        return records

    def _rows(self) -> list[sqlite3.Row]:
        connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute("SELECT * FROM load_runs ORDER BY started_at, id").fetchall()
        finally:
            connection.close()

    def _groups(self, rows: list[sqlite3.Row]) -> list[list[sqlite3.Row]]:
        groups: list[list[sqlite3.Row]] = []
        gap = timedelta(minutes=self.group_minutes)
        for row in rows:
            if groups and self._time(row["started_at"]) - self._time(groups[-1][0]["started_at"]) <= gap:
                groups[-1].append(row)
            else:
                groups.append([row])
        return groups

    def _build(self, group: list[sqlite3.Row], previous_mark: str | None) -> tuple[JobRunRecord, list[JobRunRecord]]:
        run_id = str(uuid.uuid4())
        steps = [self._step(row) for row in group]
        started = min(self._time(row["started_at"]) for row in group)
        ended = [self._time(row["finished_at"]) for row in group if row["finished_at"]]
        finished = max(ended) if ended else None
        failed = [row for row in group if row["status"] != "success"]
        dates = [step.data_max_date for step in steps if step.data_max_date]
        newest = max(dates) if dates else None
        marks = [step.as_of_date for step in steps if step.as_of_date]
        newest_mark = max(marks) if marks else None
        status, message = "success", None
        if failed:
            status = "failed"
            message = "; ".join(f"{row['source_type']}: {row['error'] or row['status']}" for row in failed)
        elif newest_mark and previous_mark and newest_mark <= previous_mark:
            status = "stale"
            message = f"Newest data {newest_mark} did not move past {previous_mark}."
        whole = JobRunRecord(
            run_id=run_id,
            job_name=self.JOB_NAME,
            project=self.PROJECT,
            step=None,
            started_at=self._iso(started),
            finished_at=self._iso(finished) if finished else None,
            duration_seconds=round((finished - started).total_seconds(), 1) if finished else None,
            status=status,
            exit_code=0 if status in ("success", "stale") else 1,
            rows_written=sum(row["records_inserted"] or 0 for row in group),
            data_max_date=newest,
            as_of_date=newest_mark,
            host="unknown",
            trigger="manual",
            message=message,
            expected_interval_hours=self.expected_interval_hours,
        )
        return whole, steps

    def _step(self, row: sqlite3.Row) -> JobRunRecord:
        started = self._time(row["started_at"])
        finished = self._time(row["finished_at"]) if row["finished_at"] else None
        mark = row["high_water_mark"]
        return JobRunRecord(
            run_id=str(uuid.uuid4()),
            job_name=self.JOB_NAME,
            project=self.PROJECT,
            step=row["source_type"],
            started_at=self._iso(started),
            finished_at=self._iso(finished) if finished else None,
            duration_seconds=round((finished - started).total_seconds(), 1) if finished else None,
            status="success" if row["status"] == "success" else "failed",
            exit_code=0 if row["status"] == "success" else 1,
            rows_written=row["records_inserted"],
            data_max_date=self._time(mark).astimezone().date().isoformat() if mark else None,
            as_of_date=self._time(mark).strftime("%Y-%m-%dT%H:%M:%SZ") if mark else None,
            host="unknown",
            trigger="manual",
            message=row["error"],
            expected_interval_hours=self.expected_interval_hours,
        )

    @staticmethod
    def _time(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)

    @staticmethod
    def _iso(value: datetime) -> str:
        return value.astimezone().isoformat(timespec="seconds")
