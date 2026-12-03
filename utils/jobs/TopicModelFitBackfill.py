"""Build a topic model fit run record from a real Prefect task and a model file on disk."""

from __future__ import annotations

import json
import socket
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from utils.jobs.JobRunLog import JobRunLog
from utils.jobs.JobRunRecord import JobRunRecord

EASTERN = ZoneInfo("America/New_York")
EXPECTED_INTERVAL_HOURS = 744


class TopicModelFitBackfill:
    """Read the Prefect API and the model artifact, then append one job run log row.

    Times and status come from the Prefect task run. The artifact mtime is only
    recorded in the message, as proof the file on disk matches that run. The
    data date comes from load_runs that finished before the fit started, not
    from the current watermark, which may have moved since then.
    """

    def __init__(
        self,
        prefect_api_url: str,
        flow_run_name: str,
        task_name: str,
        model_path: Path,
        database_path: Path | None,
        run_log: Path,
    ) -> None:
        self.prefect_api_url = prefect_api_url.rstrip("/")
        self.flow_run_name = flow_run_name
        self.task_name = task_name
        self.model_path = Path(model_path)
        self.database_path = Path(database_path) if database_path is not None else None
        self.run_log = JobRunLog(Path(run_log), "news_topics")

    def record(self) -> JobRunRecord:
        """Write one successful whole-run row and return it. Raises if the sources disagree or are missing."""
        flow_run = self.flow_run()
        task_run = self.task_run(flow_run["id"])
        self.require_completed(task_run)
        started = self.parse_time(task_run.get("start_time"))
        finished = self.parse_time(task_run.get("end_time"))
        if started is None or finished is None:
            raise RuntimeError("The Prefect task run is missing start_time or end_time.")
        artifact_mtime = self.artifact_mtime()
        watermark = self.watermark_before(started)
        seconds = (finished - started).total_seconds()
        message = (
            f"Backfilled from Prefect flow run {flow_run['name']} ({flow_run['id']}), "
            f"task {task_run.get('name')} {self.state_name(task_run)}. "
            f"Model artifact mtime {artifact_mtime.isoformat(timespec='seconds')}."
        )
        row = JobRunRecord(
            run_id=str(uuid4()),
            job_name="topic_model_fit",
            project="news_topics",
            step=None,
            started_at=started.isoformat(timespec="seconds"),
            finished_at=finished.isoformat(timespec="seconds"),
            duration_seconds=round(seconds, 1),
            status="success",
            exit_code=0,
            rows_written=None,
            data_max_date=watermark[:10] if watermark else None,
            as_of_date=watermark,
            host=socket.gethostname(),
            trigger="manual",
            message=message,
            expected_interval_hours=EXPECTED_INTERVAL_HOURS,
        )
        self.run_log.append([row])
        return row

    def flow_run(self) -> dict:
        rows = self.post(
            "/flow_runs/filter",
            {"flow_runs": {"name": {"any_": [self.flow_run_name]}}},
        )
        if not rows:
            raise RuntimeError(f"No Prefect flow run named {self.flow_run_name!r} was found.")
        return rows[0]

    def task_run(self, flow_run_id: str) -> dict:
        rows = self.post(
            "/task_runs/filter",
            {"flow_runs": {"id": {"any_": [flow_run_id]}}},
        )
        matches = [
            row
            for row in rows
            if str(row.get("name") or "").startswith(self.task_name)
            or str(row.get("task_name") or "").startswith(self.task_name)
        ]
        if not matches:
            names = [row.get("name") for row in rows]
            raise RuntimeError(
                f"No task run starting with {self.task_name!r} was found on flow run {flow_run_id}. "
                f"Tasks: {names}"
            )
        return matches[0]

    def require_completed(self, task_run: dict) -> None:
        state_type = str((task_run.get("state") or {}).get("type") or task_run.get("state_type") or "")
        if state_type.upper() not in {"COMPLETED", "STATETYPE.COMPLETED"}:
            raise RuntimeError(
                f"The Prefect task run is {state_type or 'unknown'}, not Completed. Nothing was written."
            )

    def artifact_mtime(self) -> datetime:
        if not self.model_path.is_file():
            raise RuntimeError(f"The model artifact was not found: {self.model_path}")
        return datetime.fromtimestamp(self.model_path.stat().st_mtime, tz=EASTERN)

    def watermark_before(self, started: datetime) -> str | None:
        """The newest load watermark at or before the fit started, from load_runs."""
        if self.database_path is None or not self.database_path.is_file():
            return None
        cutoff = started.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT MAX(high_water_mark) FROM load_runs "
                "WHERE status = 'success' AND finished_at <= ?",
                (cutoff,),
            ).fetchone()
            return row[0] if row else None
        finally:
            connection.close()

    def post(self, path: str, body: dict) -> list[dict]:
        url = self.prefect_api_url + path
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise RuntimeError(f"Could not reach the Prefect API at {url}: {error}") from error
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Prefect response from {path}.")
        return payload

    @staticmethod
    def parse_time(value: str | None) -> datetime | None:
        if not value:
            return None
        text = value.replace("Z", "+00:00")
        return datetime.fromisoformat(text).astimezone(EASTERN)

    @staticmethod
    def state_name(task_run: dict) -> str:
        state = task_run.get("state") or {}
        return str(state.get("name") or state.get("type") or task_run.get("state_name") or "unknown")
