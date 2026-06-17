"""Algorithm package — OWNED BY PERSON 2.

=============================================================================
PERSON 2 OWNS EVERYTHING IN THIS PACKAGE.
=============================================================================

Person 1 has provided correct, *baseline* implementations so that the full
pipeline runs end-to-end and can be measured today. They are intentionally
simple. Person 2 should treat the function signatures below as a stable
contract and replace/optimise the bodies, then write the theory, the parameter
experiments, and the accuracy discussion around them.

Data contract used by ``src/pipeline.py`` (do not change the shapes, only the
internals):

    shingling.shingle(tokens: list[str], k: int) -> set[int]
        Document tokens  ->  set of integer shingle ids (hashed k-shingles).

    minhash.generate_hash_functions(num_hashes, seed) -> HashFunctions
    minhash.minhash_signature(shingles: set[int], hashes: HashFunctions) -> list[int]
        Set of shingle ids  ->  fixed-length MinHash signature.

    lsh.lsh_candidate_pairs(sig_rdd, num_bands, rows_per_band) -> RDD[(id_a, id_b)]
        RDD[(doc_id, signature)]  ->  RDD of candidate id pairs (id_a < id_b).

    jaccard.jaccard(a: set[int], b: set[int]) -> float
    jaccard.verify_candidates(cand_rdd, shingles_rdd, threshold) -> RDD[(id_a, id_b, sim)]
        Candidate pairs  ->  pairs whose EXACT Jaccard similarity >= threshold.
"""
