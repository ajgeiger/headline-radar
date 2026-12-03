"""Entry point: python -m models.run_topic_model"""

import argparse
import sqlite3
from pathlib import Path

from utils.jobs import JobRunLog, JobRunRecorder

# The longest normal gap between fits: the Prefect schedule runs on the first of each month.
EXPECTED_INTERVAL_HOURS = 744

def build_pipeline(**kwargs):
    """Build the real topic model pipeline. Tests replace this with a stand-in."""
    from models.TopicPipeline import TopicPipeline
    return TopicPipeline(**kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the topic model on stored articles and save the results.")
    parser.add_argument("--database", type=Path, default=Path("data/headline_radar.db"),
                        help="SQLite file with the articles table (default: data/headline_radar.db).")
    parser.add_argument("--output-folder", type=Path, default=Path("outputs"),
                        help="Where tables and charts are written (default: outputs).")
    parser.add_argument("--model-folder", type=Path, default=Path("data/topic_model"),
                        help="Where the fitted model is saved (default: data/topic_model).")
    parser.add_argument("--min-topic-size", type=int, default=20,
                        help="Smallest number of articles a topic may have (default: 20).")
    parser.add_argument("--min-samples", type=int, default=5,
                        help="HDBSCAN min_samples density parameter (default: 5).")
    parser.add_argument("--cluster-selection-method", choices=["eom", "leaf"], default="eom",
                        help="HDBSCAN cluster selection method (default: eom).")
    parser.add_argument("--umap-n-neighbors", type=int, default=15,
                        help="UMAP n_neighbors for dimensionality reduction (default: 15).")
    parser.add_argument("--outlier-min-similarity", type=float, default=0.45,
                        help="Minimum cosine similarity to reassign an outlier (default: 0.45).")
    parser.add_argument("--run-log", type=Path, default=Path("job_health/job_runs.json"),
                        help="Where to record this run for the job health page (default: job_health/job_runs.json).")
    parser.add_argument("--trigger", choices=["scheduled", "manual"], default="manual",
                        help="Whether a schedule or a person started this run (default: manual).")
    parser.add_argument("--no-outlier-reduction", action="store_true",
                        help="Disable post-fit outlier reassignment.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outlier_min_similarity = None if args.no_outlier_reduction else args.outlier_min_similarity
    pipeline = build_pipeline(
        database_path=args.database,
        output_folder=args.output_folder,
        model_folder=args.model_folder,
        min_topic_size=args.min_topic_size,
        min_samples=args.min_samples,
        cluster_selection_method=args.cluster_selection_method,
        umap_n_neighbors=args.umap_n_neighbors,
        outlier_min_similarity=outlier_min_similarity,
    )
    recorder = JobRunRecorder(
        JobRunLog(args.run_log, "news_topics"), "topic_model_fit", EXPECTED_INTERVAL_HOURS, args.trigger
    )
    recorder.begin()
    try:
        pipeline.run()
    except Exception as error:
        recorder.finish("failed", exit_code=1, message=str(error))
        raise
    newest = newest_watermark(args.database)
    recorder.finish("success", data_max_date=newest[:10] if newest else None, as_of_date=newest)


def newest_watermark(database: Path) -> str | None:
    """How far the loaded news reaches, from the watermarks the loaders keep. Article dates can be wrong."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return connection.execute("SELECT MAX(high_water_mark) FROM watermarks").fetchone()[0]
    finally:
        connection.close()


if __name__ == "__main__":
    main()
