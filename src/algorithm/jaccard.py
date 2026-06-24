"""Exact Jaccard verification  ---  OWNED BY PERSON 2.

Computes the exact Jaccard similarity of the shingle sets for each candidate
pair and keeps only those at or above the threshold. Implemented with RDD joins
so it scales: the shingle sets are joined onto the candidate pairs rather than
collected to the driver.
"""
from __future__ import annotations

from pyspark import RDD


def jaccard(a: set, b: set) -> float:
    """Exact Jaccard similarity |a ∩ b| / |a ∪ b| (0.0 if both empty)."""
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def verify_candidates(
    cand_rdd: "RDD", shingles_rdd: "RDD", threshold: float
) -> "RDD":
    """Attach exact Jaccard similarity to candidate pairs and filter by threshold.

    ``cand_rdd``     : RDD[(id_a, id_b)] with id_a < id_b
    ``shingles_rdd`` : RDD[(doc_id, set[int])]
    returns          : RDD[(id_a, id_b, similarity)] with similarity >= threshold

    Two joins attach each pair's shingle sets: key by id_a to pull sh_a, rekey
    by id_b to pull sh_b. Joining keeps the shingle sets distributed instead of
    collecting them to the driver.
    """
    # Join the shingle set for the first element of each pair: (id_a, (id_b, sh_a)).
    a_joined = cand_rdd.join(shingles_rdd)

    # Rekey by id_b and join its shingle set: (id_b, ((id_a, sh_a), sh_b)).
    b_joined = a_joined.map(lambda kv: (kv[1][0], (kv[0], kv[1][1]))).join(shingles_rdd)

    def to_scored(kv):
        id_b, ((id_a, sh_a), sh_b) = kv
        return (id_a, id_b, jaccard(sh_a, sh_b))

    return b_joined.map(to_scored).filter(lambda t: t[2] >= threshold)
