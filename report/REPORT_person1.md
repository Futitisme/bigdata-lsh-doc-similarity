# Person 1 report — Data pipeline and Spark implementation

**Project:** Massive-scale document similarity detection with Apache Spark,
MinHashing and Locality Sensitive Hashing (LSH).
**Scope of this report:** Person 1 — dataset, input formats, Spark setup, data
ingestion, text preprocessing, the Spark pipeline, input/output management, and
performance measurements. The algorithm internals (shingling, MinHash, LSH,
Jaccard) and their evaluation are Person 2.

---

## 1. The task

Build a system that reads a collection of text documents (JSON or XML), parses
and preprocesses them, and feeds them through a MinHash + LSH pipeline that finds
near-duplicate documents without comparing every possible pair. Person 1 is
responsible for the data side: getting the data in, cleaning it, running it
through Spark at scale, getting the results out, and measuring performance.

## 2. What was done

A working PySpark pipeline that runs end-to-end on a real corpus and produces
similar-document pairs, with per-stage performance metrics. Concretely:

- A reproducible **dataset builder** that downloads a real corpus and emits it in
  both JSON and XML, plus a ground-truth file of known near-duplicates.
- **Ingestion** that reads both JSON and XML into a single, identical Spark
  DataFrame schema.
- **Text preprocessing** implemented with native Spark SQL functions.
- An **orchestration pipeline** combining DataFrame and RDD APIs, with clean
  interfaces where Person 2's algorithm plugs in.
- **I/O management** writing results as CSV and JSON.
- **Performance instrumentation** producing `output/metrics.json`.

The system runs and was verified: 2100 documents → 128 candidate pairs → 121
similar pairs, with identical results for JSON and XML input.

## 3. Dataset

We use the **20 Newsgroups** corpus (≈18k usenet posts across 20 topics), fetched
via scikit-learn so collection is fully reproducible and needs no web scraping.
We take 2000 documents from four topics, with headers/footers/quoting stripped so
the text is clean, and keep only documents with ≥20 words.

To have a **known ground truth** for accuracy evaluation, we inject a controlled
5% of near-duplicates: a copy of a random document with a small number of random
word edits (delete / duplicate / swap). The 100 injected pairs are recorded in
`data/raw/ground_truth.json`. This gives Person 2 verifiable positives to measure
precision and recall against, which a raw corpus alone would not provide.

Final collection: **2100 documents** (2000 originals + 100 near-duplicates),
written as 4 shards in each format.

## 4. Input formats (JSON and XML)

Every document has the same schema: `doc_id, source, title, text`.

- **JSON**: newline-delimited JSON (one object per line). This is what Spark reads
  natively and in parallel via `spark.read.json`, so it is the primary format.
- **XML**: sharded `<documents>` files. Spark has no built-in XML reader without
  an external package, so we read the files in parallel with `wholeTextFiles` and
  parse each shard with the Python standard library — no extra dependency.

Both formats are converted to the identical DataFrame, so everything downstream is
format-agnostic. One subtlety handled here: newsgroup text contains raw control
bytes that are illegal in XML 1.0; the builder strips them when writing XML so the
files are always well-formed (JSON escapes them automatically).

## 5. System architecture

```
                 ┌──────────────────────── data preparation (offline) ─────────────────────────┐
  20 Newsgroups → fetch + inject near-dups → JSON shards (data/json/) + XML shards (data/xml/)
                                                       │            + ground_truth.json
                                                       ▼
  ┌──────────────────────────────── Spark pipeline (scripts/run_pipeline.py) ────────────────────────────────┐
  │  ingest (JSON|XML) ─► DataFrame[doc_id,source,title,text]                                                 │
  │       ▼                                                                                                   │
  │  preprocess ─► DataFrame + tokens:array<string>            (native Spark SQL, no UDF)                     │
  │       ▼  (DataFrame → RDD boundary)                                                                       │
  │  shingles_rdd (doc_id, set[int]) ─► sig_rdd (doc_id, signature) ─► cand_rdd (id_a,id_b) ─► verified_rdd   │
  │       └───────────────── Person 2 algorithm (shingling │ minhash │ lsh │ jaccard) ────────────────┘      │
  │       ▼                                                                                                   │
  │  write_results ─► output/similar_pairs_csv, similar_pairs_json, metrics.json                              │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Each box is its own module in `src/`; the whole run is parameterised by
`config/config.json` and CLI overrides.

## 6. Spark implementation

- **Session** (`spark_session.py`): one place builds the `SparkSession`; the
  master is config-driven (`local[*]` now, a cluster URL later) so the same code
  scales without edits.
- **DataFrame stage** (ingest + preprocess): ingestion and cleaning are relational
  and benefit from Spark SQL's optimiser. Preprocessing — lowercase, strip
  non-letters, split, drop short tokens, remove stopwords — uses built-in SQL
  functions and a higher-order `filter`, so it runs entirely in the JVM with no
  Python UDF serialisation overhead.
- **RDD stage** (shingling → MinHash → LSH → verification): these are
  per-document set operations and key-based shuffles (group documents by LSH
  bucket, join shingle sets onto candidate pairs), which map naturally to the RDD
  API. Intermediate RDDs that are reused (`shingles_rdd`, `sig_rdd`, `cand_rdd`)
  are cached so dependent stages don't recompute them.

Using both APIs is deliberate: DataFrames where the work is relational, RDDs where
the work is key/shuffle-shaped.

## 7. Input/output management

Input directory and format are resolved from config (`--format json|xml`). Results
`(doc_a, doc_b, similarity)` are sorted by descending similarity and written as a
single CSV (for inspection/spreadsheets) and JSON (for downstream tools).
`output/metrics.json` is written every run.

## 8. Performance measurements

A lightweight stage timer wraps each stage and records wall-clock time and
counters. It also computes the headline comparison: the naive all-pairs approach
would compare `n(n-1)/2` pairs; LSH only checks the candidates it surfaces.

Run on the full 2100-document collection (defaults: k=3, num_hashes=100, bands=20,
rows=5, threshold=0.5), local mode:

| Stage | Time (s) |
|-------|----------|
| ingest | ~2.3 |
| preprocess | ~0.3 |
| shingling | ~1.2 |
| minhash | ~2.2 |
| lsh_candidates | ~0.25 |
| verify_jaccard | ~0.33 |
| write_output | ~0.75 |
| **total** | **~7.4** |

| Metric | Value |
|--------|-------|
| Documents | 2100 |
| Naive all-pairs comparisons | 2,203,950 |
| LSH candidate pairs | 128 |
| **Comparison reduction** | **~99.99%** |
| Similar pairs (≥0.5) | 121 |
| Recall of injected near-duplicates | 94% |

JSON and XML inputs produce identical downstream results, confirming the two
ingestion paths are equivalent.

## 9. How to reproduce

```bash
cd big_data && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install openjdk@17          # Spark 4.x needs Java 17, not 19
source env.sh
python scripts/01_build_dataset.py
python scripts/run_pipeline.py             # or: --format xml
```

## 10. Design decisions (the "why")

- **PySpark** over Scala: faster to build, easier to read, fits a data-science
  workflow; the distributed semantics are identical.
- **20 Newsgroups via scikit-learn**: a real, well-known corpus with zero scraping
  and full reproducibility.
- **Injected near-duplicates**: gives a ground truth so accuracy can actually be
  measured, instead of guessing whether found pairs are "really" duplicates.
- **Stdlib XML parsing** over `spark-xml`: no external package, no version-matching
  pain; the corpus is small enough per shard that per-file parsing is fine.
- **Java 17 pinned**: Spark 4.x does not support the Java 19 default on the build
  machine; pinning avoids intermittent JVM failures.
- **Baseline algorithm implementations**: Person 1 provides correct, simple
  versions of Person 2's functions so the pipeline is demonstrably working and
  measurable now; Person 2 replaces them and owns the theory and experiments.
```
