"""Accuracy evaluation helpers for Person 2's LSH experiments.

The injected pairs measure whether the system recovers the known synthetic
near-duplicates.  The exact all-pairs baseline measures LSH recall at a given
Jaccard threshold, including naturally similar documents in the corpus.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from pyspark.sql import SparkSession

from .jaccard import jaccard
from .shingling import shingle
from ..config import Config
from ..ingest import ingest
from ..io_manager import resolve_input
from ..preprocess import preprocess

Pair = tuple[str, str]


def canonical_pair(a: str, b: str) -> Pair:
    """Return a document pair in the canonical ``id_a < id_b`` order."""
    return (a, b) if a < b else (b, a)


def load_ground_truth(path: str | Path) -> set[Pair]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return {canonical_pair(row["doc_a"], row["doc_b"]) for row in records}


def load_detected_pairs(output_dir: str | Path) -> set[Pair]:
    """Read Spark's JSON result directory and return its document pairs."""
    result_dir = Path(output_dir) / "similar_pairs_json"
    pairs: set[Pair] = set()
    for part in sorted(result_dir.glob("part-*")):
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                pairs.add(canonical_pair(row["doc_a"], row["doc_b"]))
    return pairs


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def accuracy_metrics(
    detected: set[Pair],
    injected_truth: set[Pair],
    exact_truth: set[Pair] | None = None,
) -> dict[str, int | float | None]:
    """Compute injected-pair recall and, when supplied, exact precision/recall."""
    injected_hits = len(detected & injected_truth)
    metrics: dict[str, int | float | None] = {
        "detected_pairs": len(detected),
        "injected_truth_pairs": len(injected_truth),
        "injected_pairs_found": injected_hits,
        "injected_recall": _ratio(injected_hits, len(injected_truth)),
        "exact_truth_pairs": None,
        "true_positives": None,
        "false_positives": None,
        "false_negatives": None,
        "precision": None,
        "recall": None,
        "f1": None,
    }
    if exact_truth is not None:
        tp = len(detected & exact_truth)
        fp = len(detected - exact_truth)
        fn = len(exact_truth - detected)
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        metrics.update(
            exact_truth_pairs=len(exact_truth),
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1=_ratio(2 * precision * recall, precision + recall),
        )
    return metrics


def exact_pair_sets(
    spark: SparkSession,
    cfg: Config,
    fmt: str,
    shingle_size_k: int,
    thresholds: Iterable[float],
) -> dict[float, set[Pair]]:
    """Compute exact all-pairs Jaccard truth once for several thresholds.

    Only scores at or above the smallest requested threshold are collected to
    the driver.  This keeps the quadratic comparison distributed while making
    threshold sweeps inexpensive.
    """
    requested = sorted(set(thresholds))
    if not requested:
        return {}
    if any(t < 0.0 or t > 1.0 for t in requested):
        raise ValueError("similarity thresholds must be between 0 and 1")

    paths = cfg.paths.resolve()
    df = preprocess(ingest(spark, resolve_input(paths, fmt), fmt), cfg.preprocessing)
    shingles = (
        df.select("doc_id", "tokens")
        .rdd.map(
            lambda row: (
                row["doc_id"],
                shingle(list(row["tokens"]) if row["tokens"] else [], shingle_size_k),
            )
        )
        .cache()
    )
    shingles.count()

    def score_pair(pair):
        (id_a, sh_a), (id_b, sh_b) = pair
        return (id_a, id_b, jaccard(sh_a, sh_b))

    minimum = requested[0]
    scored = (
        shingles.cartesian(shingles)
        .filter(lambda pair: pair[0][0] < pair[1][0])
        .map(score_pair)
        .filter(lambda row: row[2] >= minimum)
        .collect()
    )
    shingles.unpersist()
    return {
        threshold: {
            canonical_pair(id_a, id_b)
            for id_a, id_b, similarity in scored
            if similarity >= threshold
        }
        for threshold in requested
    }
