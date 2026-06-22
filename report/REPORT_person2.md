# Person 2 report — Algorithm and evaluation

**Project:** Massive-scale document similarity detection with Apache Spark,
MinHashing and Locality Sensitive Hashing (LSH).
**Scope of this report:** Person 2 — the similarity algorithm (shingling,
MinHash, LSH banding, exact Jaccard verification), its theory, the parameter
experiments, and the accuracy/false-negative evaluation. The data pipeline,
Spark setup, ingestion, preprocessing and I/O are Person 1.

---

## 1. The problem and the idea

We must find near-duplicate documents in a collection of `n` documents. The exact
approach compares every pair and computes a similarity — that is `n(n-1)/2`
comparisons, which is `O(n^2)`. For our 2100-document corpus that is already
2,203,950 pairs; at one million documents it is ~5×10¹¹ pairs, which is
infeasible.

The strategy is to never look at most pairs. We (1) represent each document as a
set, (2) compress each set into a short fixed-length **signature** that preserves
similarity, and (3) use **Locality Sensitive Hashing** to bucket documents so
that only similar ones are ever compared. The few surviving candidate pairs are
then checked exactly. Each step is an approximation with a precise, tunable
probability of error.

---

## 2. Shingling — documents as sets

A **k-shingle** is a contiguous sequence of `k` tokens. Sliding a width-`k`
window over a document's token list yields its shingle set. For example, with
`k = 3` the tokens `[the, quick, brown, fox]` give the shingles
`{"the quick brown", "quick brown fox"}`.

Each shingle string is hashed to a 32-bit integer (CRC-32), so a document becomes
a **set of integers**. Working with integer sets makes the downstream MinHash
arithmetic fast and keeps the representation compact.

**Similarity of sets — Jaccard.** The similarity of two shingle sets `A` and `B`
is the Jaccard coefficient:

```
J(A, B) = |A ∩ B| / |A ∪ B|        (0 = disjoint, 1 = identical)
```

`k` controls specificity. Small `k` (e.g. 1 = bag of words) ignores word order
and flags documents that merely share vocabulary; large `k` requires long
verbatim runs to match, so it detects only near-identical copies. We use `k = 3`
as a balance — see §7.

---

## 3. MinHash — compressing sets while preserving Jaccard

A shingle set can be huge, and comparing sets directly is expensive. MinHash
replaces each set with a short **signature** of fixed length whose agreement rate
estimates the Jaccard similarity.

### 3.1 The MinHash property

Let `π` be a random permutation of the universe of shingle ids, and define the
MinHash of a set `S` as the smallest permuted value of its elements:

```
h(S) = min_{x ∈ S} π(x)
```

The central theorem is:

```
P[ h(A) = h(B) ] = J(A, B)
```

**Why.** Consider the element of `A ∪ B` that receives the smallest value under
`π`. The two minima are equal exactly when that smallest element belongs to both
sets, i.e. to `A ∩ B`. Under a random permutation every element of `A ∪ B` is
equally likely to be the smallest, so the probability that it lies in the
intersection is `|A ∩ B| / |A ∪ B| = J(A, B)`. ∎

### 3.2 From one hash to a signature

We use `n` independent hash functions `h_1, …, h_n` and form the signature

```
sig(S) = [ h_1(S), h_2(S), …, h_n(S) ]
```

By the MinHash property, each coordinate agrees between two documents with
probability `J(A, B)`, independently. The **fraction of matching coordinates** is
therefore an unbiased estimator of the Jaccard similarity:

```
Ĵ = (number of positions where sig(A) = sig(B)) / n
E[Ĵ] = J ,   Var[Ĵ] = J(1 − J) / n ,   stderr = sqrt(J(1−J)/n)
```

With `n = 100` hash functions the standard error is at most
`sqrt(0.25/100) = 0.05`, i.e. the estimate is typically within ±0.05 of the true
Jaccard. Longer signatures shrink the error as `1/sqrt(n)` (§7, Sweep D).

### 3.3 Implementation — universal hashing

True random permutations are impractical, so we approximate them with a family of
**universal hash functions**:

```
h(x) = (a·x + b) mod p ,   a ∈ [1, p) , b ∈ [0, p) , p prime
```

`generate_hash_functions` draws `n` random `(a, b)` pairs from a fixed seed
(reproducible across runs). `minhash_signature` computes, for each function, the
minimum hashed value over the shingle set.

**Two implementation choices (Person 2 optimisations):**

- **Vectorisation.** Instead of a Python double loop over (functions × shingles),
  the whole signature is one NumPy expression: an outer product of the
  coefficient vectors against the shingle vector, reduced by a per-function
  minimum. This makes signature length almost free in time (§7, Sweep D shows
  MinHash staying ~0.3 s even at 200 hashes).
- **Prime `p = 2³¹ − 1` (Mersenne).** Vectorising in 64-bit integers requires
  `a·s + b` to stay below 2⁶³. With a 31-bit prime every factor is below 2³¹, so
  the product is below 2⁶² and never overflows. The shingle universe (2³¹ ≈ 2.1
  billion buckets) is vastly larger than any document's shingle count, so hash
  collisions are negligible.

---

## 4. LSH banding — only compare similar documents

Even with signatures, comparing all pairs is still `O(n^2)`. LSH avoids this by
hashing **bands of the signature** so that similar documents collide into the
same bucket and dissimilar ones (almost) never do.

### 4.1 The banding scheme

Split each length-`n` signature into `b` **bands** of `r` **rows** (so
`n = b·r`). For each band, hash its `r` values together into a bucket (keyed by
band index so identical rows in different bands stay separate). **Two documents
become a candidate pair if they fall in the same bucket in at least one band.**

### 4.2 The S-curve

For a pair of true similarity `s`:

```
P(agree on one given row)     = s
P(agree on a whole band)      = s^r
P(differ on a given band)     = 1 − s^r
P(differ on all b bands)      = (1 − s^r)^b
P(become a candidate)         = 1 − (1 − s^r)^b
```

Plotting `P(candidate)` against `s` gives the characteristic **S-curve**: low for
dissimilar pairs, rising steeply through a transition region, near 1 for similar
pairs. The location of the steep transition — the point where `P ≈ 0.5` — is
approximately

```
t* ≈ (1/b)^(1/r)
```

This `t*` is the *de facto* similarity threshold the LSH stage enforces, and it is
controlled entirely by the band geometry:

- **More bands / fewer rows** (large `b`, small `r`) lowers `t*` → more sensitive,
  more candidates, fewer missed pairs, more wasted verification.
- **Fewer bands / more rows** (small `b`, large `r`) raises `t*` → stricter, fewer
  candidates, but misses moderately-similar pairs.

The art is to choose `b` and `r` so the steep part of the curve sits just above
the desired output threshold `t`. Our default `b = 20, r = 5` gives
`t* ≈ 0.55`, matched to the output threshold `t = 0.5`.

---

## 5. Exact verification — and why precision is perfect

Candidates are only *likely* to be similar. The final stage computes the **exact**
Jaccard for each candidate pair and keeps those with `J ≥ t`.

This has an important consequence. Because every reported pair has been checked
exactly, the set of reported pairs is a **subset** of the true answer (all pairs
with `J ≥ t`). Therefore:

```
LSH output ⊆ { pairs with J ≥ t }
```

LSH **cannot report a false positive** — its precision against the exact truth is
always 1.0. Its *only* possible error is a **false negative**: a genuinely similar
pair whose signatures never collided in any band. This is precisely what the
S-curve assigns a (small, tunable) miss probability to, and what §8 measures.

---

## 6. The algorithm in Spark

The four stages map cleanly onto Spark RDD transformations (data shapes shown):

```
tokens_rdd   RDD[(doc_id, list[str])]
   │  shingle(tokens, k)
shingles_rdd RDD[(doc_id, set[int])]          ── cached (reused twice)
   │  minhash_signature(·, hashes)
sig_rdd      RDD[(doc_id, list[int])]
   │  band → (band, rows) bucket key; groupByKey; pairs within bucket; distinct
cand_rdd     RDD[(id_a, id_b)]   id_a < id_b
   │  join shingle sets onto each pair; exact Jaccard; filter ≥ t
verified_rdd RDD[(id_a, id_b, similarity)]
```

Two Person 2 implementation notes: (1) the LSH bucket key is the tuple
`(band_index, rows)` itself rather than a hash of it — this is collision-free
across bands and deterministic across Spark workers; (2) verification joins the
shingle sets onto the candidate pairs (two keyed joins) rather than collecting
them to the driver, so it stays distributed.

---

## 7. Parameter experiments

34 configurations were run, each as an isolated cold-start subprocess for
comparable timings (`experiments/run_experiments.py`,
`experiments/summary.csv`). Corpus: 2100 documents.

### 7.1 Bands × rows (the core tradeoff) — `n=100, k=3, t=0.5`

| b | r | t* ≈ (1/b)^(1/r) | candidates | similar (≥0.5) |
|--:|--:|-----------------:|-----------:|---------------:|
| 1 | 100 | 1.00 | 29 | 29 |
| 5 | 20 | 0.92 | 41 | 41 |
| 10 | 10 | 0.79 | 79 | 79 |
| **20** | **5** | **0.55** | **133** | **123** |
| 25 | 4 | 0.45 | 158 | 125 |
| 50 | 2 | 0.14 | 400 | 127 |
| 100 | 1 | 0.01 | 1482 | 127 |

As `b` rises, `t*` falls, LSH becomes more sensitive, and candidates grow 29 →
1482 (a 51× swing). But the genuinely-similar pairs **plateau at 127**: the widening
gap between candidates and similar pairs is verification spent on pairs that fail
the threshold. The curve confirms the theory exactly — at strict settings
(`t* ≥ 0.79`) every candidate already exceeds 0.5, while at `b = 100` only ~9% of
candidates survive.

### 7.2 Threshold — `b=20, r=5, k=3`

Candidate count is **constant at 133** for every threshold from 0.1 to 0.9 (so is
the 99.994% comparison reduction): the threshold is a post-verification filter and
does **not** touch the LSH stage. Only the reported count changes (133 → 41 as
`t` goes 0.3 → 0.9), tracing the similarity distribution of the candidates. In
practice this means results can be re-thresholded for free without re-running LSH.

### 7.3 Shingle size `k` — `b=20, r=5, t=0.5`

| k | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|--:|--:|--:|--:|--:|--:|--:|---:|
| similar | 142 | 128 | 123 | 114 | 101 | 98 | 75 | 61 |

Larger shingles are more specific, so similarities fall and fewer pairs clear the
threshold. `k = 1` is bag-of-words (most permissive, order-blind); `k ≥ 7`
detects essentially only verbatim copies.

### 7.4 Signature length `num_hashes` — `r=5, t=0.5`

| num_hashes | 25 | 50 | 100 | 150 | 200 |
|------------|---:|---:|----:|----:|----:|
| similar | 99 | 116 | 123 | 126 | 126 |
| minhash time (s) | 0.31 | 0.34 | 0.33 | 0.37 | 0.36 |

More hashes reduce the estimator's variance (and, since `b = n/5` here, raise
sensitivity); recall climbs then plateaus by ~150. Thanks to vectorisation the
MinHash stage time is **flat** — signature length is effectively free.

---

## 8. Accuracy and false-negative evaluation

`experiments/evaluate_accuracy.py` compares LSH against (a) the 100 injected
ground-truth pairs and (b) a **naive all-pairs baseline** that computes exact
Jaccard over all 2,203,950 pairs — the complete answer a perfect detector returns
at the threshold. Because LSH verifies exactly (§5), the naive baseline isolates
its false negatives.

### 8.1 Default configuration (k=3, b=20, r=5, t=0.5)

| Reference | precision | recall | false neg | false pos |
|-----------|----------:|-------:|----------:|----------:|
| vs naive exact-Jaccard truth (127 pairs) | **1.000** | **0.969** | 4 | 0 |
| vs injected GT — *detectable* (97) | — | **1.000** | 0 | — |

- **Precision 1.000, zero false positives** — as predicted by the subset property.
- **Recall 96.9%** against the true answer: of 127 pairs that truly clear 0.5, LSH
  found 123 and missed 4 (a 3.15% false-negative rate from the probabilistic
  banding).
- **100% recall of detectable injected duplicates** (97/97). Three injected pairs
  were edited below 0.5 and are missed by the naive baseline too — a threshold
  effect, not an LSH fault.
- **30 organic near-duplicates** were discovered (real ≥0.5 pairs in 20 Newsgroups
  that were never injected — reposts and quoted replies). These are why raw
  precision *against the injected set alone* looks like 0.79: they are correct
  detections the planted labels did not anticipate.

### 8.2 False-negative rate is a tunable (the proof)

Re-evaluating across band geometries isolates the effect — precision stays pinned
at 1.000 everywhere; **only recall moves**:

| config | t* | candidates | recall vs truth | false negatives |
|--------|---:|-----------:|----------------:|----------------:|
| b=10, r=10 (strict) | 0.79 | 79 | 0.622 | 48 |
| b=20, r=5 (default) | 0.55 | 133 | 0.969 | 4 |
| b=50, r=2 (sensitive) | 0.14 | 400 | 1.000 | 0 |

This is the precision/recall tradeoff made concrete and exactly matches the
S-curve: lowering `t*` (more bands) buys recall at the cost of more candidates to
verify, while exact verification keeps precision perfect throughout.

### 8.3 A note on scale

At 2100 documents the naive baseline is *not* slower in wall-clock time (~2.3 s vs
LSH's ~2.7 s): with sparse shingle overlap and parallel execution, brute force is
cheap and LSH pays fixed overhead for hashing and shuffles. LSH's advantage is
**asymptotic** — the metric that matters is comparison reduction (99.994%). Naive
work is `O(n^2)` and becomes infeasible in the millions of documents; LSH stays
near-linear. The small corpus is chosen to make the exact ground truth tractable,
not to showcase LSH's speed.

---

## 9. Conclusions

1. **Shingling + MinHash + LSH** turns an `O(n^2)` similarity search into a
   near-linear candidate generation plus a tiny exact-verification set, with every
   approximation governed by a precise probability.
2. **MinHash** signatures estimate Jaccard with error `~1/sqrt(n)`; **LSH banding**
   shapes an S-curve whose transition `t* ≈ (1/b)^(1/r)` is tuned to the threshold.
3. **Exact verification makes precision perfect by construction**; the only error
   is false negatives, whose rate is a deliberate tradeoff (measured 37.8% → 3.15%
   → 0% as bands increase).
4. At the default operating point the detector recovers **100% of detectable
   injected duplicates** and 96.9% of all true ≥0.5 pairs, while examining 133 of
   2.2 million possible pairs.

Reproducible artifacts: `experiments/EXPERIMENTS.md` (parameter study),
`experiments/ACCURACY.md` (evaluation), `experiments/summary.csv`,
`experiments/accuracy*.json`.
