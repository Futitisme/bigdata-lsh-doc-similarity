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
    if num_bands <= 0 or rows_per_band <= 0:
        raise ValueError("num_bands and rows_per_band must both be >= 1")

    expected_length = num_bands * rows_per_band

    def validate_and_bucket(kv):
        doc_id, signature = kv
        if len(signature) != expected_length:
            raise ValueError(
                f"signature for {doc_id!r} has length {len(signature)}; "
                f"expected {expected_length}"
            )
        return _band_buckets(doc_id, signature, num_bands, rows_per_band)

    buckets = sig_rdd.flatMap(validate_and_bucket)

    # Build a set per bucket with map-side combining.  Unlike groupByKey, this
    # removes duplicate ids before the shuffle and transfers less data.
    grouped = buckets.combineByKey(
        lambda doc_id: {doc_id},
        lambda ids, doc_id: ids | {doc_id},
        lambda left, right: left | right,
    )

    def pairs_in_bucket(ids: set[str]):
        unique_sorted = sorted(ids)
        for a, b in combinations(unique_sorted, 2):
            yield (a, b)

    return grouped.values().flatMap(pairs_in_bucket).distinct()
