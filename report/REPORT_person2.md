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
# Person 2 report — Algorithms and evaluation

**Project:** Massive-scale document similarity detection with Apache Spark,
MinHashing and Locality Sensitive Hashing (LSH)
**Scope of this report:** Person 2 — k-shingling, exact Jaccard similarity,
MinHash signature generation, LSH banding and candidate generation, final exact
verification, parameter experiments, and accuracy evaluation.

---

## 1. Objective

The aim is to find duplicate and near-duplicate documents without performing an
exact comparison between every pair. For 2,100 documents, an all-pairs method
requires

\[
\binom{2100}{2} = 2,203,950
\]

comparisons. This quadratic cost becomes impractical as the collection grows.
The implemented algorithm instead represents each document by token shingles,
approximates shingle-set similarity with MinHash, and uses LSH to select a small
set of likely matches. Exact Jaccard similarity is calculated only for those
candidates.

The algorithmic data flow is:

```text
preprocessed tokens
        │
        ▼
set of hashed k-shingles
        │
        ▼
fixed-length MinHash signature
        │
        ▼
LSH bands and buckets
        │
        ▼
distinct candidate document pairs
        │
        ▼
exact Jaccard verification and threshold filtering
```

Person 1 provides the input DataFrame, preprocessing, Spark session, pipeline
orchestration, output management, and stage measurements. The algorithms in
this report operate through RDD interfaces so no complete document collection
or shingle index needs to be collected at the driver.

## 2. k-shingling

A token k-shingle is a sequence of `k` consecutive tokens. If a document has
tokens

```text
apache spark finds similar documents
```

then its 3-shingles are:

```text
apache spark finds
spark finds similar
finds similar documents
```

For a token list of length `n`, the document contains at most `n-k+1` distinct
k-shingles. Repeated shingles are removed because Jaccard similarity operates
on sets rather than multisets.

The implementation in `src/algorithm/shingling.py` hashes every shingle to a
stable unsigned 32-bit integer using CRC32. Integer identifiers reduce the
memory and communication cost of later MinHash operations. CRC32 is used here
as a deterministic identifier rather than as a cryptographic hash. Empty
documents produce an empty set; a non-empty document shorter than `k` produces
one shingle containing all its tokens.

The value of `k` controls specificity:

- A smaller `k` tolerates local edits and produces more overlap, improving
  recall but also making unrelated documents more likely to share shingles.
- A larger `k` represents longer phrases and is more selective, but a single
  insertion or deletion changes several adjacent shingles and can reduce
  near-duplicate recall.

## 3. Exact Jaccard similarity

For shingle sets `A` and `B`, exact Jaccard similarity is

\[
J(A,B) = \frac{|A \cap B|}{|A \cup B|}.
\]

It ranges from 0 for disjoint sets to 1 for identical non-empty sets. The
implementation computes the intersection and derives the union size as

\[
|A \cup B| = |A| + |B| - |A \cap B|.
\]

Two empty sets are assigned similarity 0 because they contain no evidence of
document similarity. Exact Jaccard is used in two places:

1. after LSH, to remove candidate pairs below the configured threshold; and
2. during evaluation, as an all-pairs reference against which LSH recall is
   measured.

The production pipeline never performs the second operation. It exists only as
an evaluation baseline because its complexity is quadratic.

## 4. MinHash signatures

Comparing the complete shingle sets is expensive. MinHash replaces each set
with a fixed-length signature. For a hash function `h`, one signature component
is

\[
m_h(A) = \min_{x \in A} h(x).
\]

The important MinHash property is

\[
P[m_h(A)=m_h(B)] = J(A,B).
\]

Therefore, with `m` independent hash functions, the proportion of equal
signature positions estimates Jaccard similarity.

The implementation uses seeded universal hash functions

\[
h_i(x) = (a_i x + b_i) \bmod p,
\]

where `p = 2^61-1` is larger than the 32-bit shingle space, `a_i` is non-zero,
and the coefficients are generated deterministically from the dataset seed.
Reusing the same seed makes experiments reproducible. An empty shingle set gets
a signature filled with `p`, a sentinel that cannot equal a real minimum.

Longer signatures reduce sampling error but require more hashing, memory, and
band data. The maximum standard error of a MinHash similarity estimate is
approximately `1/(2√m)`: 0.071 for 50 hashes, 0.050 for 100, and 0.035 for 200.

## 5. LSH banding and candidate generation

LSH divides an `m`-row signature into `b` bands containing `r` rows each, with

\[
m = b \times r.
\]

Each `(band index, band contents)` value defines a bucket. Two documents become
a candidate pair if every row matches in at least one band. The band index is
part of the bucket key, so equal values in different band positions do not
collide with each other.

If two documents have Jaccard similarity `s`, their probability of becoming a
candidate is approximately

\[
P(\text{candidate}) = 1-(1-s^r)^b.
\]

This produces the characteristic LSH S-curve. Its approximate transition point
is

\[
t \approx (1/b)^{1/r}.
\]

More bands with fewer rows make candidate generation permissive: recall rises,
but more pairs require exact verification. Fewer bands with more rows are
restrictive: the comparison count falls, but false negatives increase.

The Spark implementation emits a bucket key for every document band and uses
`combineByKey` to build a set of document IDs per bucket. Map-side combining
removes repeated IDs before the shuffle and transfers less data than a simple
`groupByKey`. All unordered pairs inside each bucket are emitted in canonical
`id_a < id_b` order, and `distinct()` removes pairs found in multiple bands.
The implementation also validates that signature length equals `b × r`.

## 6. Final exact verification

LSH only proposes candidates; it does not decide final similarity. Candidate
pairs are joined twice with the shingle RDD: first to attach the shingle set for
`doc_a`, and then to attach the set for `doc_b`. Exact Jaccard similarity is
computed and only rows satisfying

\[
J(A,B) \geq \tau
\]

are retained.

This stage is distributed and does not collect a document-to-shingles map at
the driver. Because every output is verified exactly, output precision against
the same hashed-shingle definition should be 1.0. The primary quality risk in
LSH is therefore false negatives: qualifying pairs that never share a band.

## 7. Evaluation methodology

### 7.1 Dataset and baseline configuration

The experiments use 2,100 documents: 2,000 documents from four categories of
20 Newsgroups and 100 injected near-duplicates. Each injected copy applies word
deletion, duplication, and swap edits to an original document. The default
configuration is:

| Parameter | Default |
|---|---:|
| Shingle size | `k=3` |
| MinHash rows | `m=100` |
| Bands | `b=20` |
| Rows per band | `r=5` |
| Exact threshold | `τ=0.5` |

### 7.2 Two forms of ground truth

The evaluation intentionally uses two reference sets:

- **Injected truth (`G`)** contains the 100 deliberately created
  near-duplicate pairs. `|D ∩ G| / |G|` measures injected-pair recall.
- **Exact truth (`E`)** contains every corpus pair whose exact shingle Jaccard
  similarity reaches the threshold. It is computed with a distributed
  Cartesian comparison and includes naturally similar documents as well as
  injected copies.

If `D` is the final detector output, the reported metrics are

\[
precision = \frac{|D \cap E|}{|D|}, \qquad
recall = \frac{|D \cap E|}{|E|},
\]

\[
F_1 = \frac{2 \cdot precision \cdot recall}{precision+recall}.
\]

Using only the injected file as complete truth would incorrectly label genuine
similarities already present in 20 Newsgroups as false positives. Exact
all-pairs truth avoids that problem.

### 7.3 Experimental procedure

The standard suite changes one factor at a time around the baseline:

- band layouts: `50×2`, `25×4`, `20×5`, `10×10`, and `5×20`;
- shingle sizes: `k=2`, `k=3`, and `k=5`;
- final thresholds: 0.3, 0.5, and 0.7;
- signature lengths: 50, 100, and 200 hashes, keeping five rows per band.

Each run records stage times, number of candidates, comparison reduction,
accepted pairs, injected recall, exact precision/recall, and F1. Outputs and
configuration are archived in `experiments/results/20260622_123351/`. Unit and
local-Spark integration tests cover shingling, deterministic MinHash generation,
Jaccard edge cases, LSH candidate deduplication, signature validation, exact
verification, and evaluation calculations.

## 8. Results

### 8.1 Banding trade-off

All banding runs use `k=3`, 100 hashes, and threshold 0.5. Exact all-pairs
evaluation finds 127 qualifying pairs.

| Bands × rows | Approx. LSH transition | Candidates | Reduction vs all pairs | Injected recall | Exact recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 50×2 | 0.141 | 370 | 99.9832% | 97% | 100% | 1.000 |
| 25×4 | 0.447 | 145 | 99.9934% | 97% | 100% | 1.000 |
| 20×5 | 0.549 | 128 | 99.9942% | 94% | 95.28% | 0.976 |
| 10×10 | 0.794 | 76 | 99.9966% | 64% | 59.84% | 0.749 |
| 5×20 | 0.923 | 43 | 99.9980% | 33% | 33.86% | 0.506 |

The results closely follow LSH theory. `50×2` is highly permissive and finds
all exact matches, but produces 370 candidates. `25×4` also finds all 127 exact
matches with only 145 candidates, making it the strongest tested trade-off.
The baseline `20×5` is slightly cheaper but misses six exact matches. The
restrictive `10×10` and `5×20` layouts save only a few dozen additional exact
comparisons while losing many true pairs. Since all layouts already reduce the
2,203,950 possible pairs by more than 99.98%, sacrificing this much recall is
not justified.

### 8.2 Shingle size

| `k` | Candidates | Exact truth pairs | Injected recall | Exact recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 2 | 142 | 134 | 99% | 96.27% | 0.981 |
| 3 | 128 | 127 | 94% | 95.28% | 0.976 |
| 5 | 109 | 118 | 80% | 85.59% | 0.922 |

Two-token shingles are more tolerant of the injected edits and recover 99 of
100 planted pairs. They also define more corpus pairs as exactly similar (134),
which reflects their lower specificity. Five-token shingles are more selective,
but their overlap is disrupted more severely by word edits, reducing injected
recall to 80%. For this near-duplicate task, `k=2` gives the best measured F1,
while `k=3` remains a reasonable balance between phrase specificity and edit
tolerance.

### 8.3 Final similarity threshold

| Threshold | LSH candidates | Exact truth pairs | Accepted pairs | Injected recall | Exact recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 128 | 182 | 128 | 95% | 70.33% | 0.826 |
| 0.5 | 128 | 127 | 121 | 94% | 95.28% | 0.976 |
| 0.7 | 128 | 89 | 89 | 76% | 100% | 1.000 |

The candidate count is unchanged because the exact threshold is applied after
LSH. At threshold 0.3, exact truth contains 182 pairs, but the `20×5` LSH layout
is tuned around a transition near 0.55 and misses many pairs with lower
similarity. At threshold 0.7, all exact qualifying pairs are present among the
same candidates. Injected recall falls to 76% because some edited copies are
genuinely below 0.7; this is threshold filtering, not an LSH error.

This demonstrates that the LSH layout and final threshold must be chosen
together. Lowering only the verifier threshold cannot recover pairs that LSH
never proposed.

### 8.4 Number of MinHash rows

| Hashes | Bands × rows | MinHash time (s) | Candidates | Injected recall | Exact recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 10×5 | 0.589 | 122 | 89% | 88.19% | 0.937 |
| 100 | 20×5 | 1.164 | 128 | 94% | 95.28% | 0.976 |
| 200 | 40×5 | 2.146 | 146 | 96% | 99.21% | 0.996 |

Increasing signature length improves recall because more five-row bands provide
additional opportunities for a true pair to collide. The cost is close to
linear in the MinHash stage: 200 hashes take roughly twice the baseline time,
while 50 take roughly half. The experiment changes both signature length and
the number of bands because `m=b×r`; its result therefore describes the complete
LSH configuration rather than isolated estimator variance.

The 200-row configuration misses only one of 127 exact pairs. However, `25×4`
with 100 hashes achieves perfect recall with almost the same candidate count
(145 versus 146) and a much shorter MinHash stage. This again favors `25×4` for
the current corpus.

### 8.5 Overall comparison reduction

Every tested configuration compares at most 370 candidates instead of
2,203,950 possible pairs. Even the most permissive experiment therefore removes
approximately 99.98% of exact comparisons. The recommended `25×4`
configuration compares 145 pairs, a 99.9934% reduction, while retaining all 127
exact matches at threshold 0.5.

## 9. Recommended configuration

For the evaluated dataset and a final threshold of 0.5, the recommended
configuration is:

| Parameter | Recommendation |
|---|---:|
| Shingle size | `k=3` |
| Signature length | 100 |
| Bands | 25 |
| Rows per band | 4 |
| Exact threshold | 0.5 |

`25×4` is preferred because it achieves precision 1.0, recall 1.0, and F1 1.0
against exact truth with only 145 candidates. Although `k=2` obtains slightly
better results than baseline banding, shingle-size and band-layout effects were
tested separately. A further combined experiment using `k=2` with `25×4` could
determine whether that combination improves injected recall without introducing
too many low-specificity matches.

The recommendation is dataset-dependent. A system prioritising maximum recall
could use `50×2`; a system requiring only very strong matches at threshold 0.7
can retain `20×5`; and a much larger cluster deployment should retune the bands
using representative validation data.

## 10. Correctness and scalability

The implementation preserves the following invariants:

- shingle and MinHash output is deterministic for a fixed seed;
- every signature contains exactly `b×r` values;
- every candidate is canonical (`doc_a < doc_b`) and distinct;
- candidates are generated only from a shared band bucket;
- every reported pair passes exact Jaccard verification;
- no full document or shingle dictionary is collected during production
  verification.

The dominant per-document MinHash cost is approximately `O(mq)`, where `q` is
the number of distinct shingles. LSH bucket emission is `O(nb)`, excluding
within-bucket pair expansion. Exact verification is proportional to the number
of candidates rather than `n²`. Very large or skewed buckets remain a potential
cost because a bucket containing `c` documents emits `c(c-1)/2` pairs. More
advanced deployments could cap pathological buckets, repartition skewed keys,
or use DataFrame-based aggregation and monitoring.

## 11. Limitations and threats to validity

- **Synthetic duplicates:** deletion, duplication, and adjacent swapping do not
  cover paraphrasing, sentence reordering, semantic equivalence, or adversarial
  duplication.
- **Dataset size and domain:** 2,100 newsgroup posts are enough to demonstrate
  the algorithm, but parameter choices may not transfer to other languages,
  document lengths, or web-scale collections.
- **Hashed shingles:** rare CRC32 collisions can make different token shingles
  share an identifier. The exact evaluation uses the same hashed representation,
  so it does not measure this collision error separately.
- **Single-seed evaluation:** the hash functions and injected edits are
  deterministic. Multiple random seeds would provide confidence intervals for
  recall.
- **Timing order:** each parameter configuration was run once in a shared Spark
  session. The first run includes more startup and cache warm-up overhead, so
  small total-time differences should not be treated as statistically robust.
  Stage scaling, especially the near-linear MinHash cost, is more informative.
- **Precision interpretation:** precision is 1.0 because exact verification
  removes below-threshold candidates. This does not mean LSH itself has no
  false-positive candidates; candidate selectivity is represented by candidate
  count, while final-output quality is represented mainly by recall.

## 12. Reproduction

From the project root:

```bash
source env.sh

# Run all algorithm and Spark integration tests.
python -m unittest discover -v

# Rebuild the latest pipeline output if required.
python scripts/run_pipeline.py

# Evaluate one output, including the slower exact all-pairs reference.
python scripts/evaluate_results.py --exact-baseline

# Run and archive the complete Person 2 experiment suite.
python scripts/run_experiments.py --preset standard
```

Each suite is stored under `experiments/results/<timestamp>/`. `summary.csv`
supports spreadsheet analysis, `summary.json` contains the same combined data,
and each experiment directory contains its parameters, accuracy, timings, and
detected pairs.

## 13. Conclusion

MinHash and LSH reduce document-similarity search from millions of possible
comparisons to at most a few hundred candidates on this dataset. The experiments
confirm the theoretical banding trade-off: permissive layouts increase recall
and candidate count, while restrictive layouts rapidly lose true pairs. Exact
verification guarantees that every final output meets the requested Jaccard
threshold.

The default `20×5` configuration reduces comparisons by 99.9942% and reaches
95.28% exact recall. Retuning to `25×4` improves exact recall to 100% while still
reducing comparisons by 99.9934%. This is the best tested balance of accuracy
and candidate reduction for the current dataset.

## References

1. A. Z. Broder, “On the resemblance and containment of documents,”
   *Compression and Complexity of Sequences*, 1997.
2. J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*,
   3rd edition, Cambridge University Press, 2020.
