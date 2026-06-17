"""Text preprocessing. Owned by Person 1.

Turns the raw ``text`` column into a normalised ``tokens`` array using native
Spark SQL functions (no Python UDF, so it stays fully distributed and fast):

1. lowercase
2. strip everything that is not a letter or whitespace
3. split on whitespace
4. drop tokens shorter than ``min_token_length``
5. drop English stopwords

The output ``tokens`` column is the input contract for Person 2's shingling.
"""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .config import PreprocessingConfig

# A compact English stopword list. Kept inline so the preprocessing is
# self-contained and easy to describe in the report.
STOPWORDS: list[str] = [
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "had", "have", "he", "her", "his", "i", "in", "is", "it",
    "its", "of", "on", "or", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was", "were", "what", "when", "which",
    "who", "will", "with", "would", "you", "your", "we", "our", "us", "not",
    "no", "do", "does", "did", "so", "if", "out", "up", "about", "all", "can",
]


def preprocess(df: DataFrame, cfg: PreprocessingConfig) -> DataFrame:
    """Add a normalised ``tokens`` (array<string>) column to ``df``."""
    clean = F.col("text")
    if cfg.lowercase:
        clean = F.lower(clean)
    if cfg.strip_non_alpha:
        # Replace any run of non-letters with a single space.
        clean = F.regexp_replace(clean, r"[^a-zA-Z]+", " ")

    df = df.withColumn("_clean", F.trim(clean))
    df = df.withColumn("_raw_tokens", F.split(F.col("_clean"), r"\s+"))

    # Drop empty and too-short tokens with a higher-order filter (stays in JVM).
    min_len = cfg.min_token_length
    tokens = F.expr(
        f"filter(_raw_tokens, x -> x != '' AND length(x) >= {min_len})"
    )
    df = df.withColumn("tokens", tokens)

    if cfg.remove_stopwords:
        stop_arr = F.array(*[F.lit(w) for w in STOPWORDS])
        df = df.withColumn("tokens", F.array_except(F.col("tokens"), stop_arr))

    return df.drop("_clean", "_raw_tokens")
