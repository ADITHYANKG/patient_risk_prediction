"""Read visit-level data. Only the needed columns are read, and patients can be
sampled while reading, so a laptop can work with a fraction of the 12M visits."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from .features import DEDUP_EXTRA_COLUMNS, MRN, REQUIRED_COLUMNS, standardize_visits

_HASH_BUCKETS = 1_000_000


def scan_visits(path: str | Path) -> pl.LazyFrame:
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No .parquet files in {p}")
        return pl.scan_parquet(files)
    if p.suffix == ".parquet":
        return pl.scan_parquet(p)
    if p.suffix == ".csv":
        return pl.scan_csv(p, infer_schema_length=10_000)
    raise ValueError(f"Unsupported visit file: {p} (use a parquet folder, .parquet or .csv)")


def load_visits(path: str | Path, sample_frac: float = 1.0, seed: int = 42) -> pl.DataFrame:
    """Load visits; with sample_frac < 1 keep that share of PATIENTS (all their visits),
    chosen by a stable hash of the MRN so the same patients are picked every run."""
    lf = scan_visits(path)
    available = lf.collect_schema().names()
    lf = lf.select(REQUIRED_COLUMNS + [c for c in DEDUP_EXTRA_COLUMNS if c in available])
    if sample_frac < 1.0:
        keep = int(sample_frac * _HASH_BUCKETS)
        lf = lf.filter(pl.col(MRN).cast(pl.Utf8).hash(seed) % _HASH_BUCKETS < keep)
    return standardize_visits(lf.collect())


def read_visit_file(path_or_buffer, name: str = "") -> pl.DataFrame:
    """Read an uploaded visit file (CSV or parquet) for inference."""
    name = name or str(path_or_buffer)
    if name.lower().endswith(".parquet"):
        return pl.read_parquet(path_or_buffer)
    return pl.read_csv(path_or_buffer, infer_schema_length=10_000)
