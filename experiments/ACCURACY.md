# Accuracy evaluation — precision, recall & false negatives

**Author:** Person 2 (algorithm & evaluation)
**Script:** `experiments/evaluate_accuracy.py`
**Corpus:** 2100 docs, 100 injected near-duplicates (`data/raw/ground_truth.json`).

## Method

In one Spark session, with identical shingles (`k`) and threshold throughout,
the script computes three pair-sets and cross-compares them:

1. **LSH output** — the pipeline's reported pairs (MinHash → LSH → exact-Jaccard
   verification ≥ threshold). Same code path as `run_pipeline.py`.
2. **Naive all-pairs baseline** — exact Jaccard over **every** pair (the full
   2,203,950 comparisons), keeping those ≥ threshold. This is the complete,
   correct answer a perfect detector returns at this threshold.
3. **Injected ground truth** — the 100 planted near-duplicate pairs.

### The key structural fact

The pipeline verifies every candidate with **exact** Jaccard, so a pair is only
reported if it is genuinely ≥ threshold. Therefore **LSH output ⊆ naive
baseline**: LSH cannot produce a false positive against the exact-Jaccard truth.
Its *only* possible error is a **false negative** — a pair that is truly ≥
threshold but that LSH's banding never proposed as a candidate. The naive
baseline measures exactly this, which is what "proves the false-negative rate."

---

## Headline result (default config: k=3, b=20, r=5, t=0.5)

| Reference | precision | recall | F1 | false neg | false pos |
|-----------|----------:|-------:|---:|----------:|----------:|
| **vs naive exact-Jaccard truth (127 pairs)** | **1.000** | **0.969** | 0.984 | **4** | **0** |
| vs injected ground truth — all 100 | 0.789* | 0.970 | — | 3** | — |
| vs injected ground truth — *detectable* (97) | — | **1.000** | — | 0 | — |

\* precision-vs-GT is **understated** — see "organic duplicates" below.
\** the 3 "missed" injected pairs are below threshold, not an LSH failure.

**Reading it:**

- **Precision = 1.000, zero false positives.** Every one of the 123 reported
  pairs is a genuine ≥0.5 near-duplicate (confirmed by the exact baseline).
- **Recall vs the true answer = 96.9%.** Of 127 pairs that truly clear 0.5, LSH
  surfaced 123 and missed **4**. That 3.15% false-negative rate is the price of
  the probabilistic banding — the S-curve assigns a small miss probability to
  pairs near the threshold.
- **Recall of detectable injected duplicates = 100%.** LSH found all 97 injected
  pairs whose exact similarity is actually ≥ 0.5. The other 3 injected pairs were
  edited (10% edit rate) hard enough to fall below 0.5 — the *naive baseline
  misses them too*, so this is a threshold choice, not an LSH defect.
- **30 "organic" near-duplicates.** The naive baseline found 127 pairs but only
  97 are injected — the other **30 are real near-duplicates already present in
  20 Newsgroups** (reposts, heavily quoted replies). LSH found 26 of them. These
  are why precision-vs-injected-GT looks like 0.79: pairs counted as "wrong" are
  actually correct discoveries the planted truth simply didn't know about. Real
  precision is 1.000.

---

## False-negative rate vs LSH sensitivity (the proof)

Re-running the evaluation across Sweep A band configs isolates the false-negative
behaviour. Precision stays pinned at 1.000 everywhere (exact verification);
**only recall moves**, and it is governed entirely by how sensitive the banding
is.

| config | S-curve t* | candidates | reported | naive truth | recall | false neg | FN-rate |
|--------|-----------:|-----------:|---------:|------------:|-------:|----------:|--------:|
| b=10, r=10 (strict) | 0.79 | 79 | 79 | 127 | 0.622 | 48 | **37.8%** |
| **b=20, r=5 (default)** | 0.55 | 133 | 123 | 127 | **0.969** | 4 | **3.15%** |
| b=50, r=2 (sensitive) | 0.14 | 400 | 127 | 127 | **1.000** | 0 | **0.0%** |

- **Strict (b=10):** the S-curve cutoff (0.79) sits well above the 0.5 threshold,
  so pairs with similarity 0.5–0.79 are rarely proposed — **48 missed, 37.8% FN**.
  High precision, poor recall.
- **Default (b=20):** cutoff ≈ 0.55, just above threshold — near-complete recall
  (96.9%) with only 133 candidates to verify. The efficient operating point.
- **Sensitive (b=50):** cutoff 0.14, far below threshold — **zero false
  negatives**, perfect recall. But it costs 400 candidates (273 verifications
  wasted on pairs that don't clear 0.5) for the same 97 injected pairs the
  default already found.

This is the precision/recall tradeoff made concrete: more bands buy recall by
spending verification effort, and exact verification keeps precision perfect
throughout. For the injected duplicates specifically, **b=20 is already optimal**
— it recovers all 97 detectable planted pairs; b=50's extra recall is entirely
organic corpus duplicates.

---

## A note on speed (honest scaling)

| config | LSH pipeline | naive all-pairs |
|--------|-------------:|----------------:|
| b=20, r=5 | ~2.7 s | ~2.3 s |

At 2100 documents the naive baseline is **not** slower in wall-clock time — with
an empty-intersection short-circuit and parallel execution, brute force handles
2.2M sparse comparisons in ~2.3 s, while LSH pays fixed overhead for signature
generation and two shuffles. **LSH's advantage is asymptotic.** The metric that
matters is *comparison reduction* (99.994%): naive work grows as O(n²) — at 1M
docs that is ~5×10¹¹ comparisons (infeasible), while LSH stays near-linear. The
crossover where LSH wins on wall-clock sits well above this dataset's size; the
small corpus is what makes the accuracy ground truth tractable, not where LSH's
speed shines.

---

## Conclusions

1. **LSH precision is exact (1.000)** at every setting — verification guarantees
   no false positives. The only error mode is false negatives.
2. **Default b=20, r=5 achieves 96.9% recall** of the true ≥0.5 pairs and **100%
   recall of detectable injected duplicates**, verifying only 133 of 2.2M pairs.
3. **The false-negative rate is a tunable** (37.8% → 3.15% → 0% as bands rise),
   trading verification cost for completeness — exactly as the S-curve predicts.
4. The evaluation also surfaced **30 organic near-duplicates** the planted ground
   truth missed, demonstrating the detector works on real, unlabelled data.

Artifacts: `experiments/accuracy.json` (default), `experiments/accuracy_b*.json`
(per-config), reproducible via `python experiments/evaluate_accuracy.py [flags]`.
