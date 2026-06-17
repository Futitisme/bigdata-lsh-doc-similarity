"""Data ingestion. Owned by Person 1.

Reads the document collection into a Spark DataFrame with a fixed schema,
supporting two on-disk formats:

* **JSON**  – newline-delimited JSON (one object per line, a.k.a. JSONL),
  read natively and distributed by ``spark.read.json``.
* **XML**   – sharded ``<documents>`` files, read in parallel with
  ``wholeTextFiles`` and parsed per-partition with the Python stdlib, so no
  external ``spark-xml`` package is required.

Both paths yield the identical schema below, so everything downstream is
format-agnostic.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Iterator

from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql.types import StringType, StructField, StructType

# The canonical document schema shared by every input format.
DOCUMENT_SCHEMA = StructType(
    [
        StructField("doc_id", StringType(), nullable=False),
        StructField("source", StringType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("text", StringType(), nullable=True),
    ]
)


def read_json(spark: SparkSession, json_dir: str) -> DataFrame:
    """Read newline-delimited JSON documents into a DataFrame."""
    return spark.read.schema(DOCUMENT_SCHEMA).json(json_dir)


def _parse_xml_documents(content: str) -> Iterator[Row]:
    """Parse one ``<documents>`` XML payload into document Rows.

    We deliberately do NOT swallow parse errors: a malformed shard should fail
    the job loudly rather than silently drop documents. The dataset builder
    sanitises text so the produced XML is always well-formed.
    """
    root = ET.fromstring(content)
    for doc in root.findall("document"):
        yield Row(
            doc_id=(doc.findtext("doc_id") or "").strip(),
            source=(doc.findtext("source") or "").strip(),
            title=(doc.findtext("title") or "").strip(),
            text=(doc.findtext("text") or "").strip(),
        )


def read_xml(spark: SparkSession, xml_dir: str) -> DataFrame:
    """Read sharded XML documents into a DataFrame (distributed by file)."""
    pattern = xml_dir.rstrip("/") + "/*.xml"
    files_rdd = spark.sparkContext.wholeTextFiles(pattern)
    rows_rdd = files_rdd.flatMap(lambda kv: list(_parse_xml_documents(kv[1])))
    return spark.createDataFrame(rows_rdd, schema=DOCUMENT_SCHEMA)


def ingest(spark: SparkSession, path: str, fmt: str) -> DataFrame:
    """Dispatch to the reader for ``fmt`` ('json' or 'xml')."""
    fmt = fmt.lower()
    if fmt == "json":
        return read_json(spark, path)
    if fmt == "xml":
        return read_xml(spark, path)
    raise ValueError(f"Unsupported input format: {fmt!r} (expected 'json' or 'xml')")
