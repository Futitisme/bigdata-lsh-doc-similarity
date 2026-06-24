# Massive-scale document similarity detection (Spark + MinHash + LSH)

Detects duplicate / near-duplicate documents in a large text collection without
comparing every pair, using **Apache Spark**, **MinHashing** and **Locality
Sensitive Hashing (LSH)**. Exact Jaccard similarity is computed only for the
candidate pairs that LSH surfaces, and pairs above a threshold are written out.

This repository is split by responsibility:

| Part | Owner | Modules |
|------|-------|---------|
| Data pipeline & Spark | **Person 1** | `src/` (except `algorithm/`), `scripts/`, dataset, config, metrics |
| Algorithm & evaluation | **Person 2** | `src/algorithm/` (shingling, MinHash, LSH, Jaccard), experiments, accuracy |

> Person 1 ships correct **baseline** implementations of the algorithm functions
> so the whole pipeline runs end-to-end today. Person 2 owns and replaces them —
> see `docs/AGENT_HANDOFF.md` and `src/algorithm/__init__.py` for the contract.

## Requirements

* Python 3.10+ (built on 3.13)
* **Java 17** — Spark 4.x does not support the Java 19 that may be your default.
* macOS/Linux

## Setup

```bash
cd big_data
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Java 17 (macOS / Homebrew):
brew install openjdk@17
```

`env.sh` wires everything up (activates the venv, points `JAVA_HOME` at Java 17,
sets `PYSPARK_PYTHON`):

```bash
source env.sh
```

## Run

```bash
# 1. Build the dataset (downloads 20 Newsgroups, writes JSON + XML + ground truth)
python scripts/01_build_dataset.py

# 2. Run the detector (JSON input by default)
python scripts/run_pipeline.py
python scripts/run_pipeline.py --format xml          # same data, XML input

# Override any LSH/algorithm parameter (used for Person 2's experiments):
python scripts/run_pipeline.py --num-bands 25 --rows-per-band 4 --num-hashes 100
python scripts/run_pipeline.py --shingle-size-k 5 --similarity-threshold 0.7
```

## Person 2: tests and experiments

Run the deterministic algorithm tests (including local Spark candidate and
verification tests):

```bash
source env.sh
python -m unittest discover -v
```

Evaluate the latest pipeline output against the injected near-duplicate pairs:

```bash
python scripts/evaluate_results.py
```

Add `--exact-baseline` to compute distributed all-pairs Jaccard truth. This is
slower, but provides true LSH precision, recall, and F1 rather than only recall
of the injected pairs:

```bash
python scripts/evaluate_results.py --exact-baseline
```

If the latest pipeline run used CLI overrides, pass the matching values to the
evaluator, for example `--shingle-size-k 5 --similarity-threshold 0.7`.

Run the complete one-factor-at-a-time parameter suite:

```bash
python scripts/run_experiments.py --preset standard
```

For a short smoke experiment, or to omit the quadratic exact baseline:

```bash
python scripts/run_experiments.py --preset quick
python scripts/run_experiments.py --preset standard --skip-exact
```

Every experiment is archived under `experiments/results/<timestamp>/`. Each
run contains its parameters, Spark timings, accuracy metrics, and pair outputs;
`summary.csv` and `summary.json` combine the entire suite for analysis. The
standard suite varies one factor at a time around the default configuration:

* band layouts: `50x2`, `25x4`, `20x5`, `10x10`, `5x20`;
* shingle sizes: `k=2,3,5`;
* similarity thresholds: `0.3,0.5,0.7`;
* signature sizes: `50,100,200` hashes with five rows per band.

Injected-pair recall and exact-baseline recall answer different questions. The
former measures recovery of planted near-duplicates; the latter also counts
naturally similar corpus documents and is the appropriate source for LSH
precision/recall claims.

## Outputs

* `output/similar_pairs_csv/` — similar pairs `(doc_a, doc_b, similarity)`, CSV
* `output/similar_pairs_json/` — same, JSON
* `output/metrics.json` — per-stage timings + counters (documents, candidate
  pairs, naive-vs-LSH comparison reduction)
* `data/raw/ground_truth.json` — known near-duplicate pairs (for accuracy eval)

## Configuration

All parameters live in `config/config.json` (Spark, dataset, preprocessing,
algorithm, paths). The constraint `num_bands × rows_per_band == num_hashes` is
validated on load.

## Project layout

```
big_data/
├── config/config.json        # all tunable parameters
├── scripts/
│   ├── 01_build_dataset.py    # dataset collection + JSON/XML conversion
│   └── run_pipeline.py        # main entry point (CLI overrides)
├── src/
│   ├── config.py              # config loading + CLI overrides
│   ├── spark_session.py       # Spark session setup
│   ├── ingest.py              # JSON/XML ingestion -> DataFrame
│   ├── preprocess.py          # text normalisation -> tokens
│   ├── pipeline.py            # end-to-end orchestration + metrics
│   ├── io_manager.py          # input resolution + result writing
│   ├── metrics.py             # stage timers + counters
│   └── algorithm/             # PERSON 2: shingling, minhash, lsh, jaccard
├── docs/AGENT_HANDOFF.md      # contract + entry points for Person 2
├── report/REPORT_person1.md   # Person 1: data pipeline and Spark
└── report/REPORT_person2.md   # Person 2: algorithms and evaluation
```
