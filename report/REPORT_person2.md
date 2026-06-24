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
