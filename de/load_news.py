"""Entry point: python -m de.load_news --source all|gdelt|rss"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from de.GdeltLoader import GdeltLoader
from de.RssLoader import RssLoader
from de.LoadResult import LoadResult
from utils.config import Config, setup_logging
from utils.http import HttpClient
from utils.jobs import JobRunLog, JobRunRecorder
from utils.storage import Database

# The longest normal gap between loads: the Prefect schedule runs Tuesday to Saturday.
EXPECTED_INTERVAL_HOURS = 72


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load new news articles from GDELT and RSS into the local database."
    )
    parser.add_argument(
        "--source",
        choices=("all", "gdelt", "rss"),
        default="all",
        help="Which source to load (default: all).",
    )
    parser.add_argument(
        "--backfill-hours",
        type=int,
        default=None,
        help=(
            "Hours of GDELT history to request when no watermark exists "
            f"(default: {Config.default_backfill_hours}). "
            "Ignored on later runs once a watermark is stored."
        ),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help="Optional path to the SQLite file (default: data/headline_radar.db).",
    )
    parser.add_argument(
        "--run-log",
        type=Path,
        default=Path("job_health/job_runs.json"),
        help="Where to record this run for the job health page (default: job_health/job_runs.json).",
    )
    parser.add_argument(
        "--trigger",
        choices=("scheduled", "manual"),
        default="manual",
        help="Whether a schedule or a person started this run (default: manual).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args(argv)


def record_step(recorder: JobRunRecorder, name: str, result: LoadResult, started: datetime, seconds: float) -> None:
    """Add one source to the run record."""
    mark = result.high_water_mark
    recorder.add_step(
        name,
        "success" if result.ok else "failed",
        started,
        seconds,
        rows_written=result.records_inserted,
        data_max_date=mark.date().isoformat() if mark else None,
        message=result.error,
    )


def record_run(recorder: JobRunRecorder, results: dict[str, LoadResult], marks: list[datetime], exit_code: int) -> None:
    """Write the whole run. The newest watermark is how far the data reaches, even when nothing new arrived."""
    newest = max(marks) if marks else None
    errors = [f"{name}: {result.error}" for name, result in results.items() if not result.ok]
    recorder.finish(
        "failed" if exit_code else "success",
        exit_code=exit_code,
        rows_written=sum(result.records_inserted for result in results.values()),
        data_max_date=newest.date().isoformat() if newest else None,
        as_of_date=newest.strftime("%Y-%m-%dT%H:%M:%SZ") if newest else None,
        message="; ".join(errors) or None,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = setup_logging(args.log_level)
    config = Config()
    if args.database is not None:
        config.database_path = Path(args.database)

    database = Database(config.database_path)
    results: dict[str, LoadResult] = {}
    exit_code = 0
    recorder = JobRunRecorder(
        JobRunLog(args.run_log, "news_topics"), "news_load", EXPECTED_INTERVAL_HOURS, args.trigger
    )
    recorder.begin()

    try:
        if args.source in {"all", "gdelt"}:
            gdelt_http = HttpClient(
                user_agent=config.user_agent,
                timeout_seconds=config.gdelt_file_timeout_seconds,
                max_retries=config.http_max_retries,
                min_interval_seconds=config.gdelt_min_interval_seconds,
                retry_after_seconds=config.gdelt_retry_after_seconds,
            )
            loader = GdeltLoader(
                database,
                gdelt_http,
                config,
                backfill_hours=args.backfill_hours,
            )
            logger.info("Starting GDELT load")
            started, clock = datetime.now().astimezone(), time.monotonic()
            try:
                results["gdelt"] = loader.run()
            except Exception as exc:
                exit_code = 1
                logger.exception("GDELT load failed: %s", exc)
                results["gdelt"] = LoadResult(0, 0, 0, None, error=str(exc))
            record_step(recorder, "gdelt", results["gdelt"], started, time.monotonic() - clock)

        if args.source in {"all", "rss"}:
            rss_http = HttpClient(
                user_agent=config.user_agent,
                timeout_seconds=config.http_timeout_seconds,
                max_retries=config.http_max_retries,
                min_interval_seconds=0.2,
                retry_after_seconds=15.0,
            )
            loader = RssLoader(database, rss_http, config)
            logger.info("Starting RSS load")
            started, clock = datetime.now().astimezone(), time.monotonic()
            try:
                results["rss"] = loader.run()
            except Exception as exc:
                exit_code = 1
                logger.exception("RSS load failed: %s", exc)
                results["rss"] = LoadResult(0, 0, 0, None, error=str(exc))
            record_step(recorder, "rss", results["rss"], started, time.monotonic() - clock)
    finally:
        counts = database.counts_by_source_type()
        total = database.count_articles()
        marks = [database.get_watermark(name) for name in results]
        database.close()

    record_run(recorder, results, [mark for mark in marks if mark], exit_code)

    print()
    print("Load summary")
    print("------------")
    for name, result in results.items():
        status = "ok" if result.ok else f"failed: {result.error}"
        print(
            f"  {name}: fetched={result.records_fetched} "
            f"inserted={result.records_inserted} "
            f"duplicates={result.records_duplicate} "
            f"watermark={result.high_water_mark} "
            f"[{status}]"
        )
    print("Database totals")
    for source_type, count in counts.items():
        print(f"  {source_type}: {count}")
    print(f"  all: {total}")
    print(f"  file: {config.database_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
