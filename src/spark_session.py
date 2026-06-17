"""Spark session setup. Owned by Person 1.

Centralises SparkSession creation so every entry point (pipeline, experiments)
uses identical configuration. The session is local by default but the master is
config-driven, so the same code runs on a cluster by changing one value.
"""
from __future__ import annotations

from pyspark.sql import SparkSession

from .config import SparkConfig


def build_spark(cfg: SparkConfig) -> SparkSession:
    """Create (or fetch) the SparkSession described by ``cfg``."""
    spark = (
        SparkSession.builder.appName(cfg.app_name)
        .master(cfg.master)
        .config("spark.sql.shuffle.partitions", cfg.shuffle_partitions)
        .config("spark.driver.memory", cfg.driver_memory)
        # Arrow speeds up DataFrame <-> Python conversions; harmless if unused.
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(cfg.log_level)
    return spark
