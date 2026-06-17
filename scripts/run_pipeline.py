"""Pipeline entry point. Owned by Person 1.

Runs the full document-similarity detection pipeline. Every algorithm/LSH
parameter can be overridden from the command line, which is what Person 2 needs
for the parameter experiments (bands, rows, k, num_hashes, threshold).

Examples:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --format xml
    python scripts/run_pipeline.py --num-bands 25 --rows-per-band 4 --num-hashes 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Document similarity detector (Spark/MinHash/LSH)")
    p.add_argument("--format", choices=["json", "xml"], default="json", help="input format")
    p.add_argument("--config", default=None, help="path to config.json")
    # Algorithm overrides (Person 2's experiment knobs).
    p.add_argument("--shingle-size-k", type=int, default=None)
    p.add_argument("--num-hashes", type=int, default=None)
    p.add_argument("--num-bands", type=int, default=None)
    p.add_argument("--rows-per-band", type=int, default=None)
    p.add_argument("--similarity-threshold", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config) if args.config else Config.load()
    cfg.with_overrides(
        algorithm_shingle_size_k=args.shingle_size_k,
        algorithm_num_hashes=args.num_hashes,
        algorithm_num_bands=args.num_bands,
        algorithm_rows_per_band=args.rows_per_band,
        algorithm_similarity_threshold=args.similarity_threshold,
    )

    metrics, n_similar = run_pipeline(cfg, fmt=args.format)

    print("\n=== RUN SUMMARY ===")
    for k, v in metrics.to_dict()["counters"].items():
        print(f"  {k}: {v}")
    print(f"  total_seconds: {metrics.to_dict()['total_seconds']}")
    print(f"  similar pairs found: {n_similar}")


if __name__ == "__main__":
    main()
