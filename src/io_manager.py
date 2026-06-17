"""Input/output management. Owned by Person 1.

Resolves which input directory/format to read and writes the final similar-pair
results to disk in both CSV (for humans / spreadsheets) and JSON (for machines).
"""
from __future__ import annotations

from pathlib import Path

from pyspark import RDD
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from .config import PathsConfig

RESULT_SCHEMA = StructType(
    [
        StructField("doc_a", StringType(), nullable=False),
        StructField("doc_b", StringType(), nullable=False),
        StructField("similarity", DoubleType(), nullable=False),
    ]
)


def resolve_input(paths: PathsConfig, fmt: str) -> str:
    """Return the input directory for the requested format."""
    fmt = fmt.lower()
    if fmt == "json":
        return paths.json_dir
    if fmt == "xml":
        return paths.xml_dir
    raise ValueError(f"Unsupported input format: {fmt!r}")


def write_results(spark: SparkSession, results_rdd: "RDD", output_dir: str) -> int:
    """Persist (doc_a, doc_b, similarity) results as CSV and JSON.

    Returns the number of result rows written. Results are sorted by descending
    similarity so the most similar pairs come first.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = spark.createDataFrame(results_rdd, schema=RESULT_SCHEMA)
    df = df.orderBy(df.similarity.desc())
    df.cache()
    count = df.count()

    # coalesce(1) keeps the output a single readable file for the report.
    (
        df.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(str(out / "similar_pairs_csv"))
    )
    df.coalesce(1).write.mode("overwrite").json(str(out / "similar_pairs_json"))
    df.unpersist()
    return count
