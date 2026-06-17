"""LSH banding & candidate generation  ---  OWNED BY PERSON 2 (baseline by Person 1).

Splits each MinHash signature into ``num_bands`` bands of ``rows_per_band``
rows. Two documents become a candidate pair if they hash to the same bucket in
at least one band. This is the step that avoids the O(n^2) all-pairs blow-up.
"""
from __future__ import annotations

import zlib
from itertools import combinations

from pyspark import RDD


def _band_buckets(doc_id: str, signature: list[int], num_bands: int, rows_per_band: int):
    """Yield ((band_index, band_hash), doc_id) for each band of one signature."""
    for band in range(num_bands):
        start = band * rows_per_band
        chunk = signature[start : start + rows_per_band]
        # Hash the band's rows together; prefix with band index so identical
        # row-tuples in different bands land in different buckets.
        key = str(band) + ":" + ",".join(map(str, chunk))
        band_hash = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
        yield ((band, band_hash), doc_id)


def lsh_candidate_pairs(sig_rdd: "RDD", num_bands: int, rows_per_band: int) -> "RDD":
    """Generate distinct candidate id pairs (id_a < id_b) from signatures.

    ``sig_rdd`` is RDD[(doc_id, signature)]. Documents sharing any band bucket
    are emitted as candidate pairs.
    """
    buckets = sig_rdd.flatMap(
        lambda kv: list(_band_buckets(kv[0], kv[1], num_bands, rows_per_band))
    )
    # Group doc_ids per bucket, then emit all within-bucket pairs.
    grouped = buckets.groupByKey().mapValues(list)

    def pairs_in_bucket(ids: list[str]):
        unique_sorted = sorted(set(ids))
        for a, b in combinations(unique_sorted, 2):
            yield ((a, b), 1)

    return grouped.flatMap(lambda kv: list(pairs_in_bucket(kv[1]))).reduceByKey(
        lambda x, y: x
    ).keys()
