from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.algorithm.evaluation import accuracy_metrics, load_detected_pairs, load_ground_truth


class EvaluationTests(unittest.TestCase):
    def test_accuracy_metrics(self) -> None:
        detected = {("a", "b"), ("a", "c")}
        injected = {("a", "b"), ("b", "c")}
        exact = {("a", "b"), ("b", "c"), ("c", "d")}
        metrics = accuracy_metrics(detected, injected, exact)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 2)
        self.assertAlmostEqual(metrics["injected_recall"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], 0.4)

    def test_result_loaders_canonicalize_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ground_truth = root / "ground_truth.json"
            ground_truth.write_text(
                json.dumps([{"doc_a": "b", "doc_b": "a"}]), encoding="utf-8"
            )
            result_dir = root / "similar_pairs_json"
            result_dir.mkdir()
            (result_dir / "part-00000").write_text(
                json.dumps({"doc_a": "b", "doc_b": "a", "similarity": 0.9}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_ground_truth(ground_truth), {("a", "b")})
            self.assertEqual(load_detected_pairs(root), {("a", "b")})


if __name__ == "__main__":
    unittest.main()
