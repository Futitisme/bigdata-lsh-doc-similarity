from __future__ import annotations

import os
import unittest

from pyspark.sql import SparkSession

from src.algorithm.jaccard import verify_candidates
from src.algorithm.lsh import lsh_candidate_pairs


class SparkAlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("AlgorithmTests")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_lsh_emits_canonical_distinct_candidates(self) -> None:
        signatures = self.spark.sparkContext.parallelize(
            [
                ("a", [1, 2, 3, 4]),
                ("b", [1, 2, 9, 9]),
                ("c", [8, 8, 3, 4]),
                ("d", [7, 7, 7, 7]),
            ]
        )
        candidates = set(lsh_candidate_pairs(signatures, 2, 2).collect())
        self.assertEqual(candidates, {("a", "b"), ("a", "c")})

    def test_lsh_rejects_wrong_signature_length(self) -> None:
        signatures = self.spark.sparkContext.parallelize([("a", [1, 2, 3])])
        with self.assertRaises(Exception):
            lsh_candidate_pairs(signatures, 2, 2).collect()

    def test_exact_candidate_verification(self) -> None:
        candidates = self.spark.sparkContext.parallelize([("a", "b"), ("a", "c")])
        shingles = self.spark.sparkContext.parallelize(
            [("a", {1, 2, 3}), ("b", {2, 3, 4}), ("c", {9})]
        )
        verified = verify_candidates(candidates, shingles, 0.5).collect()
        self.assertEqual(verified, [("a", "b", 0.5)])


if __name__ == "__main__":
    unittest.main()
