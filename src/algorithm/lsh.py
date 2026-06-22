"""LSH banding & candidate generation  ---  OWNED BY PERSON 2.

Splits each MinHash signature into ``num_bands`` bands of ``rows_per_band``
rows. Two documents become a candidate pair if they hash to the same bucket in
at least one band. This is the step that avoids the O(n^2) all-pairs blow-up.

The bucket key is ``(band_index, tuple(rows))`` itself rather than a hash of it:
the band index keeps identical row-tuples in different bands apart, and using the
exact tuple means two documents only share a bucket when their rows are truly
equal (no false merges from hash collisions). Tuples of ints are deterministic
across Spark workers, unlike Python's salted string hashing.
"""
from __future__ import annotations

from itertools import combinations

from pyspark import RDD


def _band_buckets(doc_id: str, signature: list[int], num_bands: int, rows_per_band: int):
    """Yield ((band_index, rows_tuple), doc_id) for each band of one signature."""
    for band in range(num_bands):
        start = band * rows_per_band
        rows = tuple(signature[start : start + rows_per_band])
        yield ((band, rows), doc_id)


def lsh_candidate_pairs(sig_rdd: "RDD", num_bands: int, rows_per_band: int) -> "RDD":
    """Generate distinct candidate id pairs (id_a < id_b) from signatures.

    ``sig_rdd`` is RDD[(doc_id, signature)]. Documents sharing any band bucket
    are emitted as candidate pairs.
    """
    buckets = sig_rdd.flatMap(
        lambda kv: _band_buckets(kv[0], kv[1], num_bands, rows_per_band)
    )

    def pairs_in_bucket(ids) -> list[tuple[str, str]]:
        return list(combinations(sorted(set(ids)), 2))

    # Group doc_ids per bucket, emit within-bucket pairs, dedup across bands.
    return buckets.groupByKey().flatMap(lambda kv: pairs_in_bucket(kv[1])).distinct()
