"""A JSON file that keeps the newest job runs."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from utils.jobs.JobRunRecord import JobRunRecord


class JobRunLog:
    """Read and append run records in job_health/job_runs.json.

    The file shape is {"schema_version": 1, "project": ..., "generated_at": ..., "runs": [...]}
    with the newest run first and at most max_runs rows.
    """

    SCHEMA_VERSION = 1

    def __init__(self, path: Path, project: str, max_runs: int = 500) -> None:
        self.path = Path(path)
        self.project = project
        self.max_runs = max_runs

    def runs(self) -> list[dict]:
        """Return the stored rows, newest first. A missing file gives an empty list."""
        if not self.path.is_file():
            return []
        return json.loads(self.path.read_text(encoding="utf-8")).get("runs", [])

    def append(self, records: list[JobRunRecord]) -> None:
        """Add records to the log and write the file."""
        rows = [record.to_dict() for record in records]
        self.write(rows + self.runs())

    def write(self, rows: list[dict]) -> None:
        """Replace the file with these rows, sorted newest first and cut to max_runs."""
        rows = sorted(rows, key=lambda row: row["started_at"], reverse=True)[: self.max_runs]
        document = {
            "schema_version": self.SCHEMA_VERSION,
            "project": self.project,
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "runs": rows,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def previous_marker(self, job_name: str) -> str | None:
        """How far the data had reached at the latest whole run of a job, or None.

        Jobs with several runs a day store the full time in as_of_date. Others use data_max_date.
        """
        for row in self.runs():
            if row["job_name"] == job_name and row["step"] is None:
                marker = row["as_of_date"] or row["data_max_date"]
                if marker:
                    return marker
        return None
