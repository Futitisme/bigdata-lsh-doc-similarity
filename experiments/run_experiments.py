#!/usr/bin/env python3
"""Person 2 experiment runner — parameter sweeps for the LSH similarity detector.

Runs ``scripts/run_pipeline.py`` as an isolated subprocess for each configuration
so every run is cold and directly comparable (no warm-cache bias between runs,
and a pathological config cannot crash the whole batch). For each run it:

  * saves the full ``output/metrics.json`` to ``experiments/results/<name>.json``
    (augmented with the parameters and the theoretical S-curve threshold), and
  * appends a flat row to ``experiments/summary.csv``.

Captured per run: candidate pairs, similar pairs, comparison reduction %, and
every stage's wall-clock time — the inputs for the bands/rows/k/threshold
tradeoff analysis.

Usage (from project root, after ``source env.sh``):
    python experiments/run_experiments.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "scripts" / "run_pipeline.py"
METRICS = ROOT / "output" / "metrics.json"
RESULTS_DIR = ROOT / "experiments" / "results"
SUMMARY_CSV = ROOT / "experiments" / "summary.csv"

# Cap per run so a degenerate config (e.g. 100 bands x 1 row) cannot hang the
# whole campaign; it is recorded as a timeout error and the batch continues.
RUN_TIMEOUT = 300


def exp(name, sweep, num_hashes, num_bands, rows_per_band, k=3, threshold=0.5, fmt="json"):
    return dict(
        name=name, sweep=sweep, num_hashes=num_hashes, num_bands=num_bands,
        rows_per_band=rows_per_band, k=k, threshold=threshold, fmt=fmt,
    )


def build_matrix() -> list[dict]:
    exps: list[dict] = []

    # Sweep A — bands x rows tradeoff at fixed num_hashes=100 (every factorisation).
    for b, r in [(1, 100), (2, 50), (4, 25), (5, 20), (10, 10),
                 (20, 5), (25, 4), (50, 2), (100, 1)]:
        exps.append(exp(f"A_bands_b{b:03d}_r{r:03d}", "A_bands_rows", 100, b, r))

    # Sweep B — similarity threshold (fixed b=20, r=5). Only the final filter moves.
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        exps.append(exp(f"B_thresh_t{t:0.1f}", "B_threshold", 100, 20, 5, threshold=t))

    # Sweep C — shingle size k (fixed b=20, r=5, threshold=0.5).
    for k in [1, 2, 3, 4, 5, 6, 7, 8, 10]:
        exps.append(exp(f"C_k{k:02d}", "C_shingle_k", 100, 20, 5, k=k))

    # Sweep D — signature length num_hashes (fixed rows_per_band=5, bands scale).
    for nh in [25, 50, 100, 150, 200]:
        exps.append(exp(f"D_hashes_{nh:03d}", "D_num_hashes", nh, nh // 5, 5))

    # Sweep E — input-format equivalence at default config (json vs xml).
    exps.append(exp("E_format_json", "E_format", 100, 20, 5, fmt="json"))
    exps.append(exp("E_format_xml", "E_format", 100, 20, 5, fmt="xml"))

    return exps


def run_one(e: dict) -> dict:
    args = [
        sys.executable, str(PIPELINE),
        "--format", e["fmt"],
        "--num-hashes", str(e["num_hashes"]),
        "--num-bands", str(e["num_bands"]),
        "--rows-per-band", str(e["rows_per_band"]),
        "--shingle-size-k", str(e["k"]),
        "--similarity-threshold", str(e["threshold"]),
    ]
    if METRICS.exists():
        METRICS.unlink()  # so a failed run can't return a stale file
    t0 = time.time()
    try:
        proc = subprocess.run(
            args, cwd=str(ROOT), capture_output=True, text=True, timeout=RUN_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {RUN_TIMEOUT}s"}
    wall = round(time.time() - t0, 3)
    if proc.returncode != 0:
        return {"error": f"exit {proc.returncode}", "stderr_tail": proc.stderr[-800:]}
    if not METRICS.exists():
        return {"error": "no metrics.json produced", "stderr_tail": proc.stderr[-800:]}
    data = json.loads(METRICS.read_text())
    data["wall_seconds"] = wall
    return data


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    matrix = build_matrix()
    rows: list[dict] = []
    print(f"Running {len(matrix)} experiments (timeout {RUN_TIMEOUT}s each)\n")

    for i, e in enumerate(matrix, 1):
        b, r = e["num_bands"], e["rows_per_band"]
        scurve = round((1.0 / b) ** (1.0 / r), 4)
        print(f"[{i:2d}/{len(matrix)}] {e['name']:<20s} "
              f"b={b:<3d} r={r:<3d} k={e['k']} t={e['threshold']} fmt={e['fmt']}")

        result = run_one(e)
        (RESULTS_DIR / f"{e['name']}.json").write_text(
            json.dumps({**e, "scurve_threshold": scurve, "result": result}, indent=2)
        )

        c = result.get("counters", {})
        s = result.get("stage_seconds", {})
        rows.append({
            "name": e["name"], "sweep": e["sweep"], "fmt": e["fmt"],
            "num_hashes": e["num_hashes"], "num_bands": b, "rows_per_band": r,
            "k": e["k"], "threshold": e["threshold"], "scurve_threshold": scurve,
            "num_documents": c.get("num_documents"),
            "lsh_candidate_pairs": c.get("lsh_candidate_pairs"),
            "similar_pairs": c.get("similar_pairs_above_threshold"),
            "comparison_reduction_pct": c.get("comparison_reduction_pct"),
            "t_ingest": s.get("ingest"), "t_preprocess": s.get("preprocess"),
            "t_shingling": s.get("shingling"), "t_minhash": s.get("minhash"),
            "t_lsh": s.get("lsh_candidates"), "t_verify": s.get("verify_jaccard"),
            "t_write": s.get("write_output"),
            "total_seconds": result.get("total_seconds"),
            "error": result.get("error", ""),
        })

        if "error" in result:
            print(f"      ERROR: {result['error']}")
        else:
            print(f"      candidates={c.get('lsh_candidate_pairs')} "
                  f"similar={c.get('similar_pairs_above_threshold')} "
                  f"reduction={c.get('comparison_reduction_pct')}% "
                  f"total={result.get('total_seconds')}s")

    with SUMMARY_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if not r["error"])
    print(f"\nDone: {ok}/{len(rows)} succeeded")
    print(f"Summary    -> {SUMMARY_CSV}")
    print(f"Per-run    -> {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
