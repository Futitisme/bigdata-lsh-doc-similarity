"""Configuration loading and overriding.

Single source of truth for every tunable parameter in the system. The config
is read from ``config/config.json`` and can be overridden from the command line
(see ``scripts/run_pipeline.py``). Owned by Person 1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Project root = parent of the ``src`` package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"


@dataclass
class SparkConfig:
    app_name: str = "DocSimilarityLSH"
    master: str = "local[*]"
    shuffle_partitions: int = 16
    driver_memory: str = "4g"
    log_level: str = "WARN"


@dataclass
class DatasetConfig:
    num_documents: int = 2000
    categories: list[str] = field(default_factory=list)
    near_duplicate_fraction: float = 0.05
    near_duplicate_edit_rate: float = 0.10
    random_seed: int = 42


@dataclass
class PreprocessingConfig:
    lowercase: bool = True
    strip_non_alpha: bool = True
    min_token_length: int = 2
    remove_stopwords: bool = True


@dataclass
class AlgorithmConfig:
    shingle_size_k: int = 3
    num_hashes: int = 100
    num_bands: int = 20
    rows_per_band: int = 5
    similarity_threshold: float = 0.5

    def validate(self) -> None:
        if self.num_bands * self.rows_per_band != self.num_hashes:
            raise ValueError(
                f"num_bands ({self.num_bands}) * rows_per_band ({self.rows_per_band}) "
                f"must equal num_hashes ({self.num_hashes})."
            )


@dataclass
class PathsConfig:
    raw_dir: str = "data/raw"
    json_dir: str = "data/json"
    xml_dir: str = "data/xml"
    output_dir: str = "output"

    def resolve(self, root: Path = PROJECT_ROOT) -> "PathsConfig":
        """Turn relative paths into absolute ones rooted at the project."""
        return PathsConfig(
            raw_dir=str(root / self.raw_dir),
            json_dir=str(root / self.json_dir),
            xml_dir=str(root / self.xml_dir),
            output_dir=str(root / self.output_dir),
        )


@dataclass
class Config:
    spark: SparkConfig
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    algorithm: AlgorithmConfig
    paths: PathsConfig

    @staticmethod
    def load(path: str | Path = DEFAULT_CONFIG_PATH) -> "Config":
        raw: dict[str, Any] = json.loads(Path(path).read_text())
        cfg = Config(
            spark=SparkConfig(**raw.get("spark", {})),
            dataset=DatasetConfig(**raw.get("dataset", {})),
            preprocessing=PreprocessingConfig(**raw.get("preprocessing", {})),
            algorithm=AlgorithmConfig(**raw.get("algorithm", {})),
            paths=PathsConfig(**raw.get("paths", {})),
        )
        cfg.algorithm.validate()
        return cfg

    def with_overrides(self, **overrides: Any) -> "Config":
        """Apply flat ``section_key=value`` overrides (e.g. ``algorithm_num_bands``).

        Section names contain no underscore, so the first ``_`` cleanly
        separates the section from the field name.
        """
        for dotted, value in overrides.items():
            if value is None:
                continue
            section, _, key = dotted.partition("_")
            target = getattr(self, section, None)
            if target is None or not hasattr(target, key):
                raise KeyError(f"Unknown config override: {dotted}")
            setattr(target, key, value)
        self.algorithm.validate()
        return self
