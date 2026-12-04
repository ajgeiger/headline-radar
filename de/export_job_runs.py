"""Entry point: python -m de.export_job_runs

Rebuild job_health/job_runs.json from the load_runs table. Use it once to backfill the log
with runs made before run logging existed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from utils.jobs import JobRunLog, LoadRunExporter


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export past load runs to the job run log.")
    parser.add_argument("--database", type=Path, default=Path("data/headline_radar.db"))
    parser.add_argument("--output", type=Path, default=Path("job_health/job_runs.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exporter = LoadRunExporter(args.database)
    log = JobRunLog(args.output, LoadRunExporter.PROJECT)
    log.write([record.to_dict() for record in exporter.records()])
    print(f"Wrote {len(log.runs())} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
