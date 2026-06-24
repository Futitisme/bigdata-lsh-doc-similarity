"""Evaluate the most recent detector output.

Examples:
    python scripts/evaluate_results.py
    python scripts/evaluate_results.py --exact-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.algorithm.evaluation import (  # noqa: E402
    accuracy_metrics,
    exact_pair_sets,
    load_detected_pairs,
    load_ground_truth,
)
from src.config import Config  # noqa: E402
from src.spark_session import build_spark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LSH detector accuracy")
    parser.add_argument("--config", default=None, help="path to config.json")
    parser.add_argument("--format", choices=["json", "xml"], default="json")
    parser.add_argument("--shingle-size-k", type=int, default=None)
    parser.add_argument("--similarity-threshold", type=float, default=None)
    parser.add_argument(
        "--exact-baseline",
        action="store_true",
        help="compare with distributed exact all-pairs Jaccard (slower)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="result directory containing similar_pairs_json (default: config output)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config) if args.config else Config.load()
    paths = cfg.paths.resolve()
    output_dir = Path(args.output) if args.output else Path(paths.output_dir)
    detected = load_detected_pairs(output_dir)
    injected = load_ground_truth(Path(paths.raw_dir) / "ground_truth.json")

    exact = None
    if args.exact_baseline:
        k = args.shingle_size_k or cfg.algorithm.shingle_size_k
        threshold = (
            args.similarity_threshold
            if args.similarity_threshold is not None
            else cfg.algorithm.similarity_threshold
        )
        spark = build_spark(cfg.spark)
        try:
            exact = exact_pair_sets(
                spark,
                cfg,
                args.format,
                k,
                [threshold],
            )[threshold]
        finally:
            spark.stop()

    metrics = accuracy_metrics(detected, injected, exact)
    destination = output_dir / "accuracy.json"
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Accuracy written to {destination}")


if __name__ == "__main__":
    main()
