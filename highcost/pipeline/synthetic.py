"""Synthetic (fake) visit data in the same schema as the real data.

No real patient is involved, so it is safe for demos, tests and a public showcase.
The values are random and only loosely realistic; the model's predictions on them
show that the pipeline works, not how real patients would score.

    python -m highcost.pipeline.synthetic --patients 200 --out data/sample/synthetic_visits.csv
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .features import MRN, REQUIRED_COLUMNS

DEFAULT_CCSR = ["CIR007", "CIR008", "CIR019", "END002", "END003", "END005", "RSP002", "RSP012",
                "GEN003", "MUS010", "NEO070", "DIG025", "SYM013", "FAC025", "MBD002", "INF002"]
SVC = ["Emergency", "Surgery", "Oncology", "Critical Care", "Procedural", "Behavioral Health", "__MISSING__"]
FINCLASS = ["Medicare", "Medicaid", "Commercial", "Self-Pay", "Other"]
DSCHG = ["Home", "Home with Services", "Rehab", "Transfer/Other", "Hospice", "__MISSING__"]


def make_synthetic_visits(n_patients: int = 50, start: str = "2023-01-01", end: str = "2025-11-30",
                          ccsr_codes: list[str] | None = None, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    codes = list(ccsr_codes or DEFAULT_CCSR)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    span = (d1 - d0).days
    rows = []
    for p in range(n_patients):
        risk = rng.gamma(2.0, 1.0)                      # latent sickness level
        age0 = int(rng.integers(18, 90))
        sex = rng.choice(["F", "M"])
        fin = rng.choice(FINCLASS, p=[0.4, 0.2, 0.3, 0.05, 0.05])
        chronic = rng.choice([0, 1], size=5, p=[0.6, 0.4])
        patient_codes = rng.choice(codes, size=min(4, len(codes)), replace=False)
        n_visits = max(1, int(rng.poisson(2 + 3 * risk)))
        for day in sorted(rng.integers(0, span, size=n_visits)):
            admit = d0 + timedelta(days=int(day))
            vtype = rng.choice(["OP", "ED", "IP"], p=[0.65, 0.25, 0.10] if risk < 2.5 else [0.45, 0.3, 0.25])
            base = {"OP": 800, "ED": 2500, "IP": 25000}[vtype]
            charges = float(np.round(base * rng.lognormal(0, 0.8) * (0.5 + risk / 2), 2))
            dx = list(rng.choice(patient_codes, size=int(rng.integers(1, 4)), replace=False))
            dx += [None] * (5 - len(dx))
            rows.append({
                MRN: f"SYN{p:06d}",
                "PATIENT_ADMIT_DATE": admit.isoformat(),
                "PATIENT_TOT_CHARGES": charges,
                "LOS": int(rng.integers(1, 10)) if vtype == "IP" else 0,
                "PATIENT_TYPE": vtype,
                "AGEATADMIT": age0 + (admit - d0).days // 365,
                "PATIENT_SEX": sex,
                "ISMEDICARE": int(fin == "Medicare"),
                **{f"IS_CHRONIC_{i + 1}": int(chronic[i]) for i in range(5)},
                "IS_PRE": int(rng.random() < 0.05 * risk),
                "HAS_MCC": int(vtype == "IP" and rng.random() < 0.3 * risk),
                "svc_group": "Emergency" if vtype == "ED" else rng.choice(SVC),
                "finclass_group": fin,
                "dschg_group": rng.choice(DSCHG) if vtype == "IP" else "Home",
                **{f"PATIENT_DIAG_CCSR_{i + 1}": dx[i] for i in range(5)},
            })
    return pl.DataFrame(rows).select(REQUIRED_COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(description="Write synthetic visit data (no real patients).")
    ap.add_argument("--patients", type=int, default=200)
    ap.add_argument("--out", default="data/sample/synthetic_visits.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = make_synthetic_visits(args.patients, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out) if out.suffix == ".parquet" else df.write_csv(out)
    print(f"Wrote {df.height} synthetic visits for {args.patients} patients -> {out}")


if __name__ == "__main__":
    main()
