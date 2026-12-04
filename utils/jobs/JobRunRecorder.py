"""Time one run of a job and turn it into log records."""

from __future__ import annotations

import socket
import time
import uuid
from datetime import datetime, timedelta

from utils.jobs.JobRunLog import JobRunLog
from utils.jobs.JobRunRecord import JobRunRecord


class JobRunRecorder:
    """Call begin when a job starts, add_step for each step, and finish when it ends.

    finish marks a successful run as stale when its data did not move past the data of the
    previous whole run. It compares as_of_date when given, otherwise data_max_date. Nothing is written until finish is called.
    """

    def __init__(
        self,
        log: JobRunLog,
        job_name: str,
        expected_interval_hours: int,
        trigger: str = "manual",
    ) -> None:
        self.log = log
        self.job_name = job_name
        self.expected_interval_hours = expected_interval_hours
        self.trigger = trigger
        self.run_id = str(uuid.uuid4())
        self.steps: list[JobRunRecord] = []
        self._started_at: datetime | None = None
        self._clock = 0.0

    def begin(self) -> None:
        self._started_at = datetime.now().astimezone()
        self._clock = time.monotonic()

    def add_step(
        self,
        step: str,
        status: str,
        started_at: datetime,
        seconds: float,
        rows_written: int | None = None,
        data_max_date: str | None = None,
        message: str | None = None,
    ) -> None:
        self.steps.append(
            self._record(
                step=step,
                started_at=started_at,
                seconds=seconds,
                status=status,
                exit_code=0 if status == "success" else 1,
                rows_written=rows_written,
                data_max_date=data_max_date,
                as_of_date=None,
                message=message,
            )
        )

    def finish(
        self,
        status: str,
        exit_code: int = 0,
        rows_written: int | None = None,
        data_max_date: str | None = None,
        as_of_date: str | None = None,
        message: str | None = None,
    ) -> JobRunRecord:
        """Write the whole run and its steps to the log and return the whole run row."""
        seconds = time.monotonic() - self._clock
        previous = self.log.previous_marker(self.job_name)
        marker = as_of_date or data_max_date
        if status == "success" and marker and previous and marker <= previous:
            status = "stale"
            message = f"Newest data {marker} did not move past {previous}."
        whole = self._record(
            step=None,
            started_at=self._started_at,
            seconds=seconds,
            status=status,
            exit_code=exit_code,
            rows_written=rows_written,
            data_max_date=data_max_date,
            as_of_date=as_of_date,
            message=message,
        )
        self.log.append([whole, *self.steps])
        return whole

    def _record(
        self,
        step: str | None,
        started_at: datetime,
        seconds: float,
        status: str,
        exit_code: int | None,
        rows_written: int | None,
        data_max_date: str | None,
        as_of_date: str | None,
        message: str | None,
    ) -> JobRunRecord:
        return JobRunRecord(
            run_id=self.run_id if step is None else str(uuid.uuid4()),
            job_name=self.job_name,
            project=self.log.project,
            step=step,
            started_at=started_at.isoformat(timespec="seconds"),
            finished_at=(started_at + timedelta(seconds=seconds)).isoformat(timespec="seconds"),
            duration_seconds=round(seconds, 1),
            status=status,
            exit_code=exit_code,
            rows_written=rows_written,
            data_max_date=data_max_date,
            as_of_date=as_of_date,
            host=socket.gethostname(),
            trigger=self.trigger,
            message=message,
            expected_interval_hours=self.expected_interval_hours,
        )
