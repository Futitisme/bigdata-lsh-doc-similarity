#!/usr/bin/env python3
"""Person 2 accuracy evaluation — precision / recall / false-negative analysis.

Compares the LSH pipeline against two references, in a single Spark session so
all three use identical shingles (same ``k``) and threshold:

  1. Injected ground truth (``data/raw/ground_truth.json``) — 100 known
     near-duplicate pairs. Gives recall and precision against the planted truth.

  2. Naive all-pairs baseline — exact Jaccard over EVERY pair (brute force).
     This is the complete, correct answer a perfect detector would return at the
     threshold. Because the pipeline verifies candidates with exact Jaccard, the
     LSH output is a subset of this baseline: LSH cannot report a false positive,
     so its only error is false negatives — pairs that are truly >= threshold but
     LSH never surfaced as candidates. The baseline measures exactly that.

Usage (from project root, after ``source env.sh``):
    python experiments/evaluate_accuracy.py
    python experiments/evaluate_accuracy.py --shingle-size-k 5 --similarity-threshold 0.7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.algorithm import jaccard, lsh, minhash, shingling  # noqa: E402
from src.config import Config  # noqa: E402
from src.ingest import ingest  # noqa: E402
from src.io_manager import resolve_input  # noqa: E402
from src.preprocess import preprocess  # noqa: E402
from src.spark_session import build_spark  # noqa: E402

OUT_JSON = Path(__file__).resolve().parent / "accuracy.json"


def norm(a: str, b: str) -> tuple[str, str]:
    """Order a pair canonically so set membership is direction-independent."""
    return (a, b) if a <= b else (b, a)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSH accuracy / false-negative evaluation")
    p.add_argument("--format", choices=["json", "xml"], default="json")
    p.add_argument("--config", default=None)
    p.add_argument("--shingle-size-k", type=int, default=None)
    p.add_argument("--num-hashes", type=int, default=None)
    p.add_argument("--num-bands", type=int, default=None)
    p.add_argument("--rows-per-band", type=int, default=None)
    p.add_argument("--similarity-threshold", type=float, default=None)
    return p.parse_args()


def naive_all_pairs(spark, shingles_rdd, threshold: float) -> set[tuple[str, str]]:
    """Brute-force every pair: exact Jaccard >= threshold.

    The shingle sets are broadcast and the O(n^2) pair enumeration is spread
    across the cluster (each task owns a slice of the outer index). Pairs with
    no shared shingle have Jaccard 0 and are skipped before the threshold test,
    which is mathematically identical to scoring all pairs and filtering.
    """
    sc = spark.sparkContext
    shingles = dict(shingles_rdd.collect())
    docs = sorted(shingles)
    n = len(docs)
    bcast = sc.broadcast(shingles)

    def pairs_for_i(i: int):
        d = bcast.value
        a = docs[i]
        sa = d[a]
        len_sa = len(sa)
        out = []
        for j in range(i + 1, n):
            b = docs[j]
            sb = d[b]
            inter = len(sa & sb)
            if inter:
                union = len_sa + len(sb) - inter
                if union and inter / union >= threshold:
                    out.append((a, b))
        return out

    pairs = sc.parallelize(range(n), 64).flatMap(pairs_for_i).collect()
    return {norm(a, b) for a, b in pairs}, n * (n - 1) // 2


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
    a = cfg.algorithm
    paths = cfg.paths.resolve()
    spark = build_spark(cfg.spark)

    try:
        # --- Build shingles once (shared by LSH and the naive baseline) -------
        df = ingest(spark, resolve_input(paths, args.format), args.format)
        df = preprocess(df, cfg.preprocessing)
        tokens_rdd = df.select("doc_id", "tokens").rdd.map(
            lambda r: (r["doc_id"], list(r["tokens"]) if r["tokens"] else [])
        )
        shingles_rdd = tokens_rdd.map(
            lambda kv: (kv[0], shingling.shingle(kv[1], a.shingle_size_k))
        ).cache()
        shingles_rdd.count()

        # --- LSH pipeline (the same code path run_pipeline uses) --------------
        t0 = time.perf_counter()
        hashes = minhash.generate_hash_functions(a.num_hashes, seed=cfg.dataset.random_seed)
        sig_rdd = shingles_rdd.mapValues(
            lambda sh: minhash.minhash_signature(sh, hashes)
        ).cache()
        cand_rdd = lsh.lsh_candidate_pairs(sig_rdd, a.num_bands, a.rows_per_band).cache()
        n_candidates = cand_rdd.count()
        verified = jaccard.verify_candidates(cand_rdd, shingles_rdd, a.similarity_threshold)
        lsh_pairs = {norm(x, y) for x, y, _ in verified.collect()}
        lsh_seconds = time.perf_counter() - t0

        # --- Naive all-pairs baseline -----------------------------------------
        t0 = time.perf_counter()
        naive_pairs, naive_comparisons = naive_all_pairs(
            spark, shingles_rdd, a.similarity_threshold
        )
        naive_seconds = time.perf_counter() - t0

        # --- Ground truth ------------------------------------------------------
        gt_raw = json.loads((Path(paths.raw_dir) / "ground_truth.json").read_text())
        gt_pairs = {norm(p["doc_a"], p["doc_b"]) for p in gt_raw}
    finally:
        spark.stop()

    # --- Metrics --------------------------------------------------------------
    def pr(found: set, relevant: set) -> tuple[float, float, float]:
        tp = len(found & relevant)
        precision = tp / len(found) if found else 0.0
        recall = tp / len(relevant) if relevant else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    # LSH vs the exact-Jaccard truth (naive baseline) — the false-negative test.
    missed = naive_pairs - lsh_pairs          # LSH false negatives
    false_pos = lsh_pairs - naive_pairs       # expected empty (exact verification)
    p_naive, r_naive, f1_naive = pr(lsh_pairs, naive_pairs)

    # LSH and naive vs injected ground truth.
    gt_detectable = gt_pairs & naive_pairs    # injected pairs actually >= threshold
    gt_below = gt_pairs - naive_pairs         # injected pairs below threshold (not LSH's fault)
    organic = naive_pairs - gt_pairs          # real >= threshold pairs that were NOT injected
    p_gt, r_gt, f1_gt = pr(lsh_pairs, gt_pairs)
    recall_gt_detectable = (
        len(lsh_pairs & gt_pairs) / len(gt_detectable) if gt_detectable else 0.0
    )

    report = {
        "config": {
            "k": a.shingle_size_k, "num_hashes": a.num_hashes,
            "num_bands": a.num_bands, "rows_per_band": a.rows_per_band,
            "threshold": a.similarity_threshold, "format": args.format,
        },
        "counts": {
            "ground_truth_pairs": len(gt_pairs),
            "lsh_candidate_pairs": n_candidates,
            "lsh_reported_pairs": len(lsh_pairs),
            "naive_pairs_above_threshold": len(naive_pairs),
            "naive_comparisons": naive_comparisons,
        },
        "lsh_vs_naive_truth": {
            "true_positives": len(lsh_pairs & naive_pairs),
            "false_negatives": len(missed),
            "false_positives": len(false_pos),
            "precision": round(p_naive, 4),
            "recall": round(r_naive, 4),
            "false_negative_rate": round(len(missed) / len(naive_pairs), 4) if naive_pairs else 0.0,
            "f1": round(f1_naive, 4),
        },
        "vs_injected_ground_truth": {
            "gt_found_by_lsh": len(lsh_pairs & gt_pairs),
            "gt_detectable_at_threshold": len(gt_detectable),
            "gt_below_threshold": len(gt_below),
            "recall_all_gt": round(r_gt, 4),
            "recall_detectable_gt": round(recall_gt_detectable, 4),
            "precision_vs_gt": round(p_gt, 4),
            "organic_non_injected_pairs": len(organic),
        },
        "timing_seconds": {
            "lsh_pipeline": round(lsh_seconds, 3),
            "naive_all_pairs": round(naive_seconds, 3),
            "speedup_x": round(naive_seconds / lsh_seconds, 1) if lsh_seconds else None,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))

    # --- Human-readable summary ----------------------------------------------
    c = report["counts"]
    ln = report["lsh_vs_naive_truth"]
    gt = report["vs_injected_ground_truth"]
    tm = report["timing_seconds"]
    print("\n" + "=" * 64)
    print(f" ACCURACY EVALUATION  (k={a.shingle_size_k}, b={a.num_bands}, "
          f"r={a.rows_per_band}, t={a.similarity_threshold}, {args.format})")
    print("=" * 64)
    print(f"  Ground-truth injected pairs    : {c['ground_truth_pairs']}")
    print(f"  LSH candidate pairs            : {c['lsh_candidate_pairs']}")
    print(f"  LSH reported pairs (>= t)      : {c['lsh_reported_pairs']}")
    print(f"  Naive all-pairs (>= t)         : {c['naive_pairs_above_threshold']}"
          f"   [{c['naive_comparisons']:,} comparisons]")
    print("-" * 64)
    print(" LSH vs naive exact-Jaccard truth (the false-negative test):")
    print(f"   precision={ln['precision']}  recall={ln['recall']}  f1={ln['f1']}")
    print(f"   false negatives={ln['false_negatives']}  "
          f"false positives={ln['false_positives']}  "
          f"FN-rate={ln['false_negative_rate']}")
    print("-" * 64)
    print(" vs injected ground truth (100 planted near-duplicates):")
    print(f"   recall (all 100)        = {gt['recall_all_gt']}  "
          f"({gt['gt_found_by_lsh']}/{c['ground_truth_pairs']})")
    print(f"   recall (detectable)     = {gt['recall_detectable_gt']}  "
          f"({gt['gt_found_by_lsh']}/{gt['gt_detectable_at_threshold']})")
    print(f"   precision vs GT         = {gt['precision_vs_gt']}  "
          f"(understated; see organic pairs)")
    print(f"   injected pairs below t  = {gt['gt_below_threshold']}  (not an LSH miss)")
    print(f"   organic (non-injected) near-dups found = {gt['organic_non_injected_pairs']}")
    print("-" * 64)
    print(f" timing: LSH {tm['lsh_pipeline']}s vs naive {tm['naive_all_pairs']}s "
          f"({tm['speedup_x']}x faster)")
    print("=" * 64)
    print(f" full report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
