"""End-to-end pipeline orchestration. Owned by Person 1.

Wires the data pipeline together and calls Person 2's algorithm functions
through their documented interface:

    ingest (JSON/XML)  ->  preprocess (tokens)  ->  [DataFrame boundary]
    shingles RDD  ->  MinHash signatures  ->  LSH candidate pairs
    ->  exact Jaccard verification  ->  write results

Timing and counters are recorded at every stage via ``Metrics`` so the report
has real performance numbers, including the LSH-vs-naive comparison reduction.
"""
from __future__ import annotations

from pyspark.sql import SparkSession

from .algorithm import jaccard, lsh, minhash, shingling
from .config import Config
from .ingest import ingest
from .io_manager import resolve_input, write_results
from .metrics import Metrics
from .preprocess import preprocess
from .spark_session import build_spark


def run_pipeline(
    cfg: Config, fmt: str = "json", spark: SparkSession | None = None
) -> tuple[Metrics, int]:
    """Run the full detection pipeline. Returns (metrics, num_similar_pairs)."""
    metrics = Metrics()
    paths = cfg.paths.resolve()
    own_spark = spark is None
    if spark is None:
        spark = build_spark(cfg.spark)

    a = cfg.algorithm

    try:
        # 1. Ingestion -------------------------------------------------------
        with metrics.timer("ingest"):
            input_path = resolve_input(paths, fmt)
            df = ingest(spark, input_path, fmt)
            n_docs = df.count()
        metrics.set("num_documents", n_docs)
        metrics.set("input_format", fmt)

        # 2. Preprocessing ---------------------------------------------------
        with metrics.timer("preprocess"):
            df = preprocess(df, cfg.preprocessing)
            tokens_rdd = df.select("doc_id", "tokens").rdd.map(
                lambda r: (r["doc_id"], list(r["tokens"]) if r["tokens"] else [])
            )

        # 3. Shingling (Person 2) -------------------------------------------
        with metrics.timer("shingling"):
            k = a.shingle_size_k
            shingles_rdd = tokens_rdd.map(
                lambda kv: (kv[0], shingling.shingle(kv[1], k))
            ).cache()
            shingles_rdd.count()  # materialise so later stages reuse the cache

        # 4. MinHash signatures (Person 2) ----------------------------------
        with metrics.timer("minhash"):
            hashes = minhash.generate_hash_functions(
                a.num_hashes, seed=cfg.dataset.random_seed
            )
            sig_rdd = shingles_rdd.mapValues(
                lambda sh: minhash.minhash_signature(sh, hashes)
            ).cache()
            sig_rdd.count()  # materialise so this stage's time is attributed here

        # 5. LSH candidate pairs (Person 2) ---------------------------------
        with metrics.timer("lsh_candidates"):
            cand_rdd = lsh.lsh_candidate_pairs(
                sig_rdd, a.num_bands, a.rows_per_band
            ).cache()
            n_candidates = cand_rdd.count()
        metrics.record_comparison_reduction(n_docs, n_candidates)

        # 6. Exact Jaccard verification (Person 2) --------------------------
        with metrics.timer("verify_jaccard"):
            verified_rdd = jaccard.verify_candidates(
                cand_rdd, shingles_rdd, a.similarity_threshold
            ).cache()
            n_similar = verified_rdd.count()
        metrics.set("similar_pairs_above_threshold", n_similar)

        # 7. Output ----------------------------------------------------------
        with metrics.timer("write_output"):
            written = write_results(spark, verified_rdd, paths.output_dir)
        metrics.set("rows_written", written)

        metrics.save(f"{paths.output_dir}/metrics.json")
        return metrics, n_similar
    finally:
        if own_spark:
            spark.stop()
