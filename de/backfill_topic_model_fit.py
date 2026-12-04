"""Entry point: python -m de.backfill_topic_model_fit

Append one topic_model_fit row to the job run log from a real Prefect task run
and the model artifact on disk. It does not invent times or status.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from utils.jobs.TopicModelFitBackfill import TopicModelFitBackfill


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill one topic model fit into the job run log from Prefect and the model file."
    )
    parser.add_argument(
        "--prefect-api-url",
        default=os.environ.get("PREFECT_API_URL", "http://127.0.0.1:4200/api"),
        help="Prefect API URL (default: PREFECT_API_URL or http://127.0.0.1:4200/api).",
    )
    parser.add_argument("--flow-run-name", default="invaluable-clam", help="Prefect flow run name to look up.")
    parser.add_argument(
        "--task-name",
        default="headline_radar_topic_model",
        help="Prefect task name prefix to look up.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("data/topic_model/topic_model.joblib"),
        help="Path to the fitted model artifact.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/headline_radar.db"),
        help="SQLite file with load_runs, used only to recover the data date at fit time.",
    )
    parser.add_argument(
        "--run-log",
        type=Path,
        default=Path("job_health/job_runs.json"),
        help="Job run log to append to (default: job_health/job_runs.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    backfill = TopicModelFitBackfill(
        prefect_api_url=args.prefect_api_url,
        flow_run_name=args.flow_run_name,
        task_name=args.task_name,
        model_path=args.model,
        database_path=args.database,
        run_log=args.run_log,
    )
    record = backfill.record()
    print(json.dumps(record.to_dict(), indent=2))
    print(f"Wrote the record to {args.run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
