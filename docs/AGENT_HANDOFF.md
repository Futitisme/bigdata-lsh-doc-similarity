# Handoff to Person 2 (algorithm & evaluation)

Audience: the AI agent implementing **Person 2**. This is the contract. Person 1
(data pipeline + Spark) is complete and verified. Your job is everything under
`src/algorithm/` plus the experiments, accuracy discussion, and the algorithm/
theory parts of the report and presentation.

## What already works (do not rebuild)

- `scripts/01_build_dataset.py` → builds `data/json/`, `data/xml/`, and
  `data/raw/ground_truth.json` (known near-duplicate pairs).
- `src/ingest.py` → reads JSON (JSONL) **and** XML into one DataFrame with schema
  `(doc_id, source, title, text)`.
- `src/preprocess.py` → adds a normalised `tokens: array<string>` column.
- `src/pipeline.py` → orchestrates ingest → preprocess → **your algorithm** →
  verify → output, timing every stage into `output/metrics.json`.
- `scripts/run_pipeline.py` → entry point with CLI overrides for every parameter.

Run it now to see the baseline end-to-end:
```bash
source env.sh
python scripts/01_build_dataset.py     # once
python scripts/run_pipeline.py
```

## The interface contract (keep the shapes, change the internals)

The pipeline calls exactly these four functions. Optimise / rewrite the bodies
(this is your deliverable + theory), but keep the signatures and data shapes so
`src/pipeline.py` keeps working unchanged.

```python
# src/algorithm/shingling.py
shingle(tokens: list[str], k: int) -> set[int]
    # document tokens -> set of integer shingle ids (hashed k-shingles)

# src/algorithm/minhash.py
generate_hash_functions(num_hashes: int, seed: int) -> HashFunctions
minhash_signature(shingles: set[int], hashes: HashFunctions) -> list[int]
    # length == num_hashes

# src/algorithm/lsh.py
lsh_candidate_pairs(sig_rdd, num_bands, rows_per_band) -> RDD[(id_a, id_b)]
    # sig_rdd is RDD[(doc_id, signature)]; emit candidate pairs with id_a < id_b

# src/algorithm/jaccard.py
jaccard(a: set[int], b: set[int]) -> float
verify_candidates(cand_rdd, shingles_rdd, threshold) -> RDD[(id_a, id_b, sim)]
    # shingles_rdd is RDD[(doc_id, set[int])]; keep pairs with exact sim >= threshold
```

Constraint enforced by `src/config.py`: `num_bands * rows_per_band == num_hashes`.

## Where the data shapes live in the pipeline

In `src/pipeline.py`:
- `tokens_rdd`   : `RDD[(doc_id, list[str])]`
- `shingles_rdd` : `RDD[(doc_id, set[int])]`  (cached)
- `sig_rdd`      : `RDD[(doc_id, list[int])]` (cached)
- `cand_rdd`     : `RDD[(id_a, id_b)]`         (cached)
- `verified_rdd` : `RDD[(id_a, id_b, sim)]`

## Running parameter experiments (your task)

Every knob is a CLI flag — no code edits needed:
```bash
python scripts/run_pipeline.py --num-bands 50 --rows-per-band 2 --num-hashes 100
python scripts/run_pipeline.py --num-bands 10 --rows-per-band 10 --num-hashes 100
python scripts/run_pipeline.py --shingle-size-k 5 --similarity-threshold 0.7
```
Each run rewrites `output/metrics.json` (timings, `lsh_candidate_pairs`,
`comparison_reduction_pct`, `similar_pairs_above_threshold`). Capture these per
configuration for the bands/rows tradeoff analysis. The S-curve threshold is
approximately `(1/num_bands)^(1/rows_per_band)`.

## Accuracy evaluation (your task)

`data/raw/ground_truth.json` is a list of `{doc_a, doc_b}` known near-duplicate
pairs (injected copies with small edits). Compare the pipeline output
(`output/similar_pairs_*`) against it to compute precision/recall. A naive
all-pairs baseline (compute exact Jaccard over `shingles_rdd` Cartesian-joined)
gives the ground-truth-at-threshold to measure LSH false negatives.

Baseline reference numbers (config defaults: k=3, num_hashes=100, b=20, r=5,
threshold=0.5, 2100 docs): 128 candidate pairs, 121 above threshold, 94% recall
of injected near-duplicates, ~99.99% fewer comparisons than naive all-pairs.
Identical results for JSON and XML input.

## Rules

- Do **not** change function signatures or the RDD shapes above.
- Do **not** edit `src/ingest.py`, `src/preprocess.py`, `src/pipeline.py`,
  `src/io_manager.py`, `src/spark_session.py`, `src/metrics.py` — those are
  Person 1's. If you need a different shape, raise it; don't fork the pipeline.
- New parameters go in `config/config.json` + `src/config.py` (ask Person 1).
