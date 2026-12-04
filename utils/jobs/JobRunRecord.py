"""One row of the job run log."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class JobRunRecord:
    """One run of a job, or one step inside a run.

    A whole run has step set to None. A step row names the step. Times are ISO 8601
    with an offset. data_max_date is the newest data day the run saw, as YYYY-MM-DD.
    """

    run_id: str
    job_name: str
    project: str
    step: str | None
    started_at: str
    finished_at: str | None
    duration_seconds: float | None
    status: str
    exit_code: int | None
    rows_written: int | None
    data_max_date: str | None
    as_of_date: str | None
    host: str
    trigger: str
    message: str | None
    expected_interval_hours: int

    def to_dict(self) -> dict:
        return asdict(self)
