"""Run reproducible Person 2 parameter experiments and archive every result."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.algorithm.evaluation import (  # noqa: E402
    accuracy_metrics,
    exact_pair_sets,
    load_detected_pairs,
    load_ground_truth,
)
from src.config import Config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.spark_session import build_spark  # noqa: E402


BASELINE = {
    "shingle_size_k": 3,
    "num_hashes": 100,
    "num_bands": 20,
    "rows_per_band": 5,
    "similarity_threshold": 0.5,
}


def experiment_suite(preset: str) -> list[tuple[str, dict]]:
    """Return a one-factor-at-a-time suite around the documented baseline."""
    quick = [
        ("baseline", BASELINE),
        ("bands_50x2", {**BASELINE, "num_bands": 50, "rows_per_band": 2}),
        ("bands_10x10", {**BASELINE, "num_bands": 10, "rows_per_band": 10}),
    ]
    if preset == "quick":
        return quick
    return [
        ("baseline", BASELINE),
        ("bands_50x2", {**BASELINE, "num_bands": 50, "rows_per_band": 2}),
        ("bands_25x4", {**BASELINE, "num_bands": 25, "rows_per_band": 4}),
        ("bands_10x10", {**BASELINE, "num_bands": 10, "rows_per_band": 10}),
        ("bands_5x20", {**BASELINE, "num_bands": 5, "rows_per_band": 20}),
        ("shingle_k2", {**BASELINE, "shingle_size_k": 2}),
        ("shingle_k5", {**BASELINE, "shingle_size_k": 5}),
        ("threshold_03", {**BASELINE, "similarity_threshold": 0.3}),
        ("threshold_07", {**BASELINE, "similarity_threshold": 0.7}),
        (
            "hashes_50_10x5",
            {**BASELINE, "num_hashes": 50, "num_bands": 10, "rows_per_band": 5},
        ),
        (
            "hashes_200_40x5",
            {**BASELINE, "num_hashes": 200, "num_bands": 40, "rows_per_band": 5},
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and archive LSH experiments")
    parser.add_argument("--preset", choices=["quick", "standard"], default="standard")
    parser.add_argument("--format", choices=["json", "xml"], default="json")
    parser.add_argument("--config", default=None, help="path to base config.json")
    parser.add_argument("--results-dir", default="experiments/results")
    parser.add_argument(
        "--skip-exact",
        action="store_true",
        help="skip the slower exact all-pairs precision/recall baseline",
    )
    return parser.parse_args()


def configured(base: Config, parameters: dict) -> Config:
    cfg = deepcopy(base)
    for key, value in parameters.items():
        setattr(cfg.algorithm, key, value)
    cfg.algorithm.validate()
    return cfg


def archive_output(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "similar_pairs_csv", "similar_pairs_json"):
        item = source / name
        target = destination / name
        if item.is_dir():
            shutil.copytree(item, target)
        elif item.exists():
            shutil.copy2(item, target)


def flatten_result(record: dict) -> dict:
    row = {"experiment": record["experiment"], **record["parameters"]}
    row.update({f"stage_{k}_seconds": v for k, v in record["metrics"]["stage_seconds"].items()})
    row.update(record["metrics"]["counters"])
    row["total_seconds"] = record["metrics"]["total_seconds"]
    row.update(record["accuracy"])
    return row


def main() -> None:
    args = parse_args()
    base = Config.load(args.config) if args.config else Config.load()
    suite = experiment_suite(args.preset)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.results_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    base_paths = base.paths.resolve()
    injected = load_ground_truth(Path(base_paths.raw_dir) / "ground_truth.json")
    spark = build_spark(base.spark)
    records: list[dict] = []

    try:
        exact_by_k: dict[int, dict[float, set[tuple[str, str]]]] = {}
        if not args.skip_exact:
            for k in sorted({parameters["shingle_size_k"] for _, parameters in suite}):
                thresholds = {
                    parameters["similarity_threshold"]
                    for _, parameters in suite
                    if parameters["shingle_size_k"] == k
                }
                print(f"\n=== EXACT BASELINE: k={k}, thresholds={sorted(thresholds)} ===")
                exact_by_k[k] = exact_pair_sets(spark, base, args.format, k, thresholds)

        for index, (name, parameters) in enumerate(suite, start=1):
            print(f"\n=== EXPERIMENT {index}/{len(suite)}: {name} ===")
            cfg = configured(base, parameters)
            metrics, _ = run_pipeline(cfg, fmt=args.format, spark=spark)
            output_dir = Path(cfg.paths.resolve().output_dir)
            detected = load_detected_pairs(output_dir)
            exact = None
            if not args.skip_exact:
                exact = exact_by_k[parameters["shingle_size_k"]][
                    parameters["similarity_threshold"]
                ]
            accuracy = accuracy_metrics(detected, injected, exact)

            experiment_dir = run_dir / f"{index:02d}_{name}"
            archive_output(output_dir, experiment_dir)
            (experiment_dir / "accuracy.json").write_text(
                json.dumps(accuracy, indent=2), encoding="utf-8"
            )
            record = {
                "experiment": name,
                "parameters": parameters,
                "metrics": metrics.to_dict(),
                "accuracy": accuracy,
            }
            records.append(record)
            (experiment_dir / "run.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
    finally:
        spark.stop()

    (run_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    rows = [flatten_result(record) for record in records]
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "config.json").write_text(json.dumps(asdict(base), indent=2), encoding="utf-8")
    print(f"\nExperiment results written to {run_dir}")


if __name__ == "__main__":
    main()
