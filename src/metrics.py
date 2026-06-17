"""Performance measurement utilities. Owned by Person 1.

A tiny, dependency-free stage timer plus a metrics collector. Used to produce
the performance numbers the report needs (per-stage wall-clock time, document
counts, candidate-pair counts, and the LSH vs naive comparison reduction).
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class Metrics:
    """Accumulates timing and counter measurements over a single run."""

    stage_seconds: dict[str, float] = field(default_factory=dict)
    counters: dict[str, Any] = field(default_factory=dict)

    @contextmanager
    def timer(self, stage: str) -> Iterator[None]:
        """Time a code block and record its wall-clock duration under ``stage``."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + elapsed
            print(f"[metrics] stage '{stage}' took {elapsed:.3f}s")

    def set(self, key: str, value: Any) -> None:
        self.counters[key] = value
        print(f"[metrics] {key} = {value}")

    def naive_pair_count(self, n_docs: int) -> int:
        """Number of pairs the brute-force all-pairs approach would compare."""
        return n_docs * (n_docs - 1) // 2

    def record_comparison_reduction(self, n_docs: int, n_candidate_pairs: int) -> None:
        """Record how many comparisons LSH saves versus the naive baseline."""
        naive = self.naive_pair_count(n_docs)
        self.set("naive_all_pairs", naive)
        self.set("lsh_candidate_pairs", n_candidate_pairs)
        if naive > 0:
            reduction = 1.0 - (n_candidate_pairs / naive)
            self.set("comparison_reduction_pct", round(100.0 * reduction, 4))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_seconds": {k: round(v, 4) for k, v in self.stage_seconds.items()},
            "counters": self.counters,
            "total_seconds": round(sum(self.stage_seconds.values()), 4),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        print(f"[metrics] written to {path}")
