# Parameter experiments — MinHash + LSH document similarity

**Author:** Person 2 (algorithm & evaluation)
**Corpus:** 2100 documents (2000 originals + 100 injected near-duplicates), 20 Newsgroups.
**Algorithm build:** NumPy-vectorised MinHash, Mersenne prime `2**31 - 1`.

## Method

`experiments/run_experiments.py` runs `scripts/run_pipeline.py` as an **isolated
subprocess** for each configuration. Each run therefore starts from a cold JVM,
so timings are directly comparable and no warm cache leaks between runs. Every
run's full `output/metrics.json` is saved to `experiments/results/<name>.json`
and flattened into `experiments/summary.csv`.

34 runs across 5 sweeps. All 34 succeeded. Metrics captured per run: candidate
pairs, similar pairs (≥ threshold), comparison-reduction %, and per-stage time.

The **theoretical S-curve threshold** — the similarity at which LSH detects a
pair with ~50% probability — is `t* ≈ (1/b)^(1/r)`. The full detection
probability is `P(detect) = 1 - (1 - s^r)^b` for a pair of similarity `s`.

---

## Sweep A — bands × rows (the core tradeoff)

Fixed `num_hashes=100, k=3, threshold=0.5`. Every factorisation `b × r = 100`.

| bands `b` | rows `r` | S-curve `t*` | candidates | similar (≥0.5) | precision* | recall** |
|----------:|---------:|-------------:|-----------:|---------------:|-----------:|---------:|
| 1 | 100 | 1.00 | 29 | 29 | 100% | 23% |
| 2 | 50 | 0.986 | 30 | 30 | 100% | 24% |
| 4 | 25 | 0.946 | 39 | 39 | 100% | 31% |
| 5 | 20 | 0.923 | 41 | 41 | 100% | 32% |
| 10 | 10 | 0.794 | 79 | 79 | 100% | 62% |
| **20** | **5** | **0.549** | **133** | **123** | **92%** | **97%** |
| 25 | 4 | 0.447 | 158 | 125 | 79% | 98% |
| 50 | 2 | 0.141 | 400 | 127 | 32% | 100% |
| 100 | 1 | 0.010 | 1482 | 127 | 9% | 100% |

\* precision = similar / candidates (fraction of candidates that survive exact verification)
\** recall ≈ similar / 127 (127 = the most similar pairs any config found at t=0.5; full ground-truth recall is in Part 3)

**What happens.** More bands → lower S-curve threshold → LSH becomes more
sensitive and surfaces more candidates (29 → 1482, a 51× swing). But the number
of genuinely similar pairs **plateaus at 127**. The growing gap between
candidates and similar pairs is pure waste — candidate pairs that exact Jaccard
then rejects:

- At `b ≤ 10` (`t* ≥ 0.79`) every candidate clears the 0.5 threshold (precision
  100%). LSH only proposes near-identical documents — but it **misses** many
  true duplicates (recall as low as 23%): the S-curve cutoff sits far above 0.5,
  so pairs with similarity 0.5–0.79 are never even proposed.
- At `b = 100, r = 1` LSH proposes a pair if it shares **any single** of 100
  MinHash values. 1482 candidates, but only 127 survive — **91% of verification
  work is wasted**, and recall gains nothing over `b = 50`.

**The sweet spot is `b = 20, r = 5` (the default).** It reaches 97% of all
detectable pairs (123 of 127) while keeping 92% candidate precision. Pushing to
`b = 50` recovers the last 4 pairs but triples the candidate set (133 → 400);
the marginal recall is not worth 3× the verification cost. This is the textbook
precision/recall knob, and the numbers show its diminishing returns precisely.

`lsh_candidates` stage time confirms the cost: 0.67 s at `b = 1` → 1.41 s at
`b = 100`, since more bands emit more buckets and more pairs to deduplicate.

---

## Sweep B — similarity threshold

Fixed `b=20, r=5, k=3`. Only the final Jaccard filter moves.

| threshold | candidates | similar | comparison reduction |
|----------:|-----------:|--------:|---------------------:|
| 0.1 | 133 | 133 | 99.994% |
| 0.2 | 133 | 133 | 99.994% |
| 0.3 | 133 | 133 | 99.994% |
| 0.4 | 133 | 131 | 99.994% |
| 0.5 | 133 | 123 | 99.994% |
| 0.6 | 133 | 111 | 99.994% |
| 0.7 | 133 | 89 | 99.994% |
| 0.8 | 133 | 60 | 99.994% |
| 0.9 | 133 | 41 | 99.994% |

**What happens.** Candidate count and comparison-reduction are **identical (133,
99.994%) across every threshold** — the threshold is a *post-verification filter*
and has no effect on the LSH stage. This is an important architectural point:
the expensive part (banding + candidate generation) is decoupled from the
threshold, so you can re-threshold results for free without re-running LSH.

The similar-pair curve also reveals the **similarity distribution of the
candidates**: all 133 have Jaccard ≥ 0.3, then they thin out — 41 pairs are
≥ 0.9 (near-verbatim), 123 are ≥ 0.5. The injected near-duplicates (10% edit
rate) mostly land in the 0.5–0.9 band, which is why 0.5 is a sensible operating
threshold.

---

## Sweep C — shingle size *k*

Fixed `b=20, r=5, threshold=0.5`.

| k | candidates | similar |
|--:|-----------:|--------:|
| 1 | 162 | 142 |
| 2 | 137 | 128 |
| 3 | 133 | 123 |
| 4 | 120 | 114 |
| 5 | 110 | 101 |
| 6 | 102 | 98 |
| 7 | 91 | 80 |
| 8 | 81 | 75 |
| 10 | 72 | 61 |

**What happens.** Both counts fall monotonically as `k` grows. Larger shingles
are more specific: a 10-token window is far rarer than a single token, so two
documents share proportionally fewer shingles and their Jaccard similarity
drops — fewer pairs clear the threshold *and* fewer collide into LSH buckets.

- `k = 1` is bag-of-words: it ignores word order entirely, so it flags documents
  that merely share vocabulary (142 similar — the most permissive, and the most
  prone to semantic false positives).
- `k = 3` (default) balances specificity against robustness to small edits.
- `k ≥ 7` detects essentially only near-verbatim copies (the injected
  near-duplicates with edits start to fall below threshold), so recall drops.

---

## Sweep D — signature length `num_hashes`

Fixed `rows_per_band=5` (bands scale as `b = num_hashes / 5`), `k=3, t=0.5`.

| num_hashes | bands | S-curve `t*` | candidates | similar | minhash time |
|-----------:|------:|-------------:|-----------:|--------:|-------------:|
| 25 | 5 | 0.725 | 102 | 99 | 0.31 s |
| 50 | 10 | 0.631 | 121 | 116 | 0.34 s |
| 100 | 20 | 0.549 | 133 | 123 | 0.33 s |
| 150 | 30 | 0.507 | 136 | 126 | 0.37 s |
| 200 | 40 | 0.478 | 150 | 126 | 0.36 s |

**What happens.** Longer signatures improve two things at once here: (1) the
MinHash estimate of Jaccard has lower variance, and (2) because `b` scales with
`num_hashes`, the S-curve threshold drops, raising sensitivity. Similar pairs
climb 99 → 126 and then **plateau** — beyond `num_hashes = 150` there is no
recall gain, only more candidates (136 → 150). Caveat: this sweep conflates
estimate-precision with band-count; to isolate precision alone you would hold
`b` fixed and vary `r`.

**Headline performance result:** the MinHash stage stays at **~0.3 s even at 200
hashes** — essentially flat. This is the payoff of the NumPy vectorisation (Part
1): signature length is now almost free, where the original Python double-loop
would have scaled linearly with `num_hashes`.

---

## Sweep E — input-format equivalence

Default config, JSON vs XML ingestion.

| format | candidates | similar | ingest time |
|--------|-----------:|--------:|------------:|
| JSON | 133 | 123 | 3.04 s |
| XML | 133 | 123 | 3.83 s |

**Identical downstream results**, confirming the two ingestion paths produce the
same DataFrame. XML is slightly slower to read (Python stdlib parsing vs Spark's
native JSON reader), but everything after ingestion is byte-for-byte equivalent.

---

## Cross-cutting observations

**Stage timing profile** (typical run, seconds): ingest ~3.0, preprocess ~0.5,
shingling ~3.1, minhash ~0.33, lsh ~0.7, verify ~1.9, write ~1.8. The dominant
costs are **ingest and shingling** (the latter includes materialising tokens
from the DataFrame on the first RDD action). MinHash — historically the
bottleneck — is now the cheapest compute stage.

**Comparison reduction is overwhelming in every configuration.** The naive
all-pairs baseline is 2,203,950 comparisons. Even the pathological `b=100, r=1`
(1482 candidates) avoids **99.93%** of them; the default avoids **99.994%**. LSH
turns an O(n²) problem into a near-linear scan plus a tiny verification set.

## Recommended operating point

`num_hashes=100, b=20, r=5, k=3, threshold=0.5` — 97% of detectable pairs at 92%
candidate precision, ~11 s end-to-end. Raise `b` only if maximum recall is
required and the extra verification cost is acceptable; raise `k` to restrict
detection to near-verbatim copies; the threshold can be tuned post-hoc for free.

Raw data: `experiments/summary.csv` and `experiments/results/*.json`.
