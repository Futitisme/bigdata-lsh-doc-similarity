from __future__ import annotations

import unittest

from src.algorithm.jaccard import jaccard
from src.algorithm.minhash import generate_hash_functions, minhash_signature
from src.algorithm.shingling import shingle


class ShinglingTests(unittest.TestCase):
    def test_k_shingles_are_unique_and_deterministic(self) -> None:
        tokens = ["one", "two", "three", "one", "two"]
        result = shingle(tokens, 2)
        self.assertEqual(len(result), 3)
        self.assertEqual(result, shingle(tokens, 2))

    def test_short_and_empty_documents(self) -> None:
        self.assertEqual(len(shingle(["only"], 3)), 1)
        self.assertEqual(shingle([], 3), set())

    def test_invalid_k(self) -> None:
        with self.assertRaises(ValueError):
            shingle(["text"], 0)


class JaccardTests(unittest.TestCase):
    def test_known_similarity(self) -> None:
        self.assertAlmostEqual(jaccard({1, 2, 3}, {2, 3, 4}), 0.5)
        self.assertEqual(jaccard({1}, {1}), 1.0)
        self.assertEqual(jaccard({1}, {2}), 0.0)

    def test_empty_sets_follow_project_contract(self) -> None:
        self.assertEqual(jaccard(set(), set()), 0.0)


class MinHashTests(unittest.TestCase):
    def test_hash_generation_is_seeded(self) -> None:
        self.assertEqual(generate_hash_functions(20, 42), generate_hash_functions(20, 42))
        self.assertNotEqual(generate_hash_functions(20, 42), generate_hash_functions(20, 43))

    def test_signature_shape_and_identity(self) -> None:
        hashes = generate_hash_functions(50, 42)
        first = minhash_signature({1, 2, 3}, hashes)
        second = minhash_signature({3, 2, 1}, hashes)
        self.assertEqual(len(first), 50)
        self.assertEqual(first, second)

    def test_empty_signature_uses_sentinel(self) -> None:
        hashes = generate_hash_functions(5, 42)
        self.assertEqual(minhash_signature(set(), hashes), [hashes.prime] * 5)


if __name__ == "__main__":
    unittest.main()
