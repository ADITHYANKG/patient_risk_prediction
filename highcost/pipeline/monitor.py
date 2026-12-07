"""Monitoring: has the incoming data (or the model's accuracy) drifted since training?

    python -m highcost.pipeline.monitor --input data/processed/adi_cost
    python -m highcost.pipeline.monitor --input new_visits.parquet --period 17

At training time train.py saves reference_profile.json next to the model: binned
distributions (aggregates only, no patient rows) of every feature and of the risk
scores on the TEST period, the most recent data the model was checked on. This script builds the same features
for a new period, compares them with the PSI (population stability index) and, when
the period after it is already observed, also checks accuracy against the outcomes.

PSI rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant drift.
Exit code 0 = OK, 1 = alert (so a scheduler / CI job can notify someone).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .config import load_config, resolve
from .registry import PROFILE_FILE
SCORE_EDGES = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
_PSI_EPS = 1e-4
TOP_CATEGORIES = 20
OTHER = "__OTHER__"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Profiles and PSI
# ---------------------------------------------------------------------------
def _numeric_bins(values: np.ndarray, edges: list[float]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / max(counts.sum(), 1)


def _categorical_bins(values: pd.Series, categories: list[str]) -> np.ndarray:
    v = values.astype(str).where(values.astype(str).isin(categories), OTHER)
    counts = v.value_counts()
    props = np.array([counts.get(c, 0) for c in categories + [OTHER]], dtype=float)
    return props / max(props.sum(), 1)


def build_profile(X: pd.DataFrame, cat_cols: list[str], scores=None, bins: int = 10,
                  max_rows: int = 200_000, seed: int = 0) -> dict:
    """Reference distributions: numeric -> decile edges + share per bin,
    categorical -> share of the top categories (+ other), scores -> share per risk band."""
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    features = {}
    for c in X.columns:
        if c in cat_cols:
            cats = X[c].astype(str).value_counts().head(TOP_CATEGORIES).index.tolist()
            features[c] = {"type": "categorical", "categories": cats,
                           "props": _categorical_bins(X[c], cats).tolist()}
        else:
            vals = X[c].to_numpy(dtype=float)
            edges = np.unique(np.quantile(vals, np.linspace(0, 1, bins + 1)[1:-1])).tolist()
            features[c] = {"type": "numeric", "edges": edges, "props": _numeric_bins(vals, edges).tolist()}
    profile = {"rows": int(len(X)), "features": features}
    if scores is not None:
        profile["scores"] = {"edges": SCORE_EDGES,
                             "props": _numeric_bins(np.asarray(scores, dtype=float), SCORE_EDGES).tolist(),
                             "mean": float(np.mean(scores))}
    return profile


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _PSI_EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _PSI_EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compare(profile: dict, X: pd.DataFrame, scores=None) -> tuple[pd.DataFrame, float | None]:
    """PSI of every profiled feature (and of the scores) on new data."""
    rows = []
    for c, ref in profile["features"].items():
        if c not in X.columns:
            continue
        if ref["type"] == "categorical":
            cur = _categorical_bins(X[c], ref["categories"])
        else:
            cur = _numeric_bins(X[c].to_numpy(dtype=float), ref["edges"])
        rows.append({"feature": c, "psi": psi(ref["props"], cur)})
    table = pd.DataFrame(rows, columns=["feature", "psi"])
    score_psi = None
    if scores is not None and "scores" in profile:
        cur = _numeric_bins(np.asarray(scores, dtype=float), profile["scores"]["edges"])
        score_psi = psi(profile["scores"]["props"], cur)
    return table, score_psi


def load_profile(model_dir: str | Path) -> dict | None:
    path = resolve(model_dir) / PROFILE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def status(value: float | None, warn: float, alert: float) -> str:
    if value is None or np.isnan(value):
        return "n/a"
    return "ALERT" if value > alert else "watch" if value > warn else "ok"


# ---------------------------------------------------------------------------
# Monitoring run
# ---------------------------------------------------------------------------
def monitor(cfg: dict, visits, model_dir=None, period: int | None = None) -> tuple[Path, dict]:
    from .metrics import summarize
    from .predict import HighCostPredictor
    from .train import labelled_dataset

    mcfg = cfg.get("monitor", {})
    warn, alert = mcfg.get("psi_warn", 0.10), mcfg.get("psi_alert", 0.25)
    top_n = mcfg.get("top_features", 20)
    max_auc_drop = mcfg.get("max_auc_drop", 0.05)

    predictor = HighCostPredictor.from_config(cfg, model_dir)
    bundle = predictor.bundle
    profile = load_profile(bundle.model_dir)
    if profile is None:
        raise FileNotFoundError(
            f"No {PROFILE_FILE} in {bundle.model_dir}. It is written by train.py; "
            "models trained before Dec 2026 (the notebook model) do not have one - retrain first.")

    feats_cfg = dict(cfg, features=predictor.features_cfg)
    labelled, _, window = labelled_dataset(visits, feats_cfg, ccsr_codes=bundle.ccsr_codes)
    periods = predictor.period_features(visits)
    # default: the latest COMPLETE period (a half-observed period looks like drift)
    period = window["last_complete_period"] if period is None else period
    current = periods.filter(pl.col("PERIOD") == period)
    if current.height == 0:
        raise ValueError(f"No patient has visits in period {period}.")
    X = predictor.matrix(current)
    scores = predictor.predict_proba(X)
    _log(f"Period {period}: {len(X):,} patients scored, mean risk {scores.mean():.3f}")

    drift, score_psi = compare(profile, X, scores)
    importance = dict(zip(bundle.feature_cols, bundle.model.get_feature_importance()))
    drift["importance"] = drift["feature"].map(importance).fillna(0.0)
    drift["status"] = [status(v, warn, alert) for v in drift["psi"]]
    drift = drift.sort_values("importance", ascending=False).reset_index(drop=True)
    top = drift.head(top_n)

    # Accuracy on the latest period whose outcome is already observed.
    perf = None
    if labelled.height:
        last = labelled.filter(pl.col("PERIOD") == labelled["PERIOD"].max())
        y = last["target_high_cost"].to_numpy()
        if len(np.unique(y)) == 2:
            perf = summarize(y, predictor.predict_proba(predictor.matrix(last)), predictor.threshold)
            perf["period"] = int(last["PERIOD"][0])
    ref_auc = bundle.meta.get("metrics", {}).get("test", {}).get("auc")

    alerts = []
    if status(score_psi, warn, alert) == "ALERT":
        alerts.append(f"risk score distribution PSI {score_psi:.3f} > {alert}")
    for _, r in top[top["status"] == "ALERT"].iterrows():
        alerts.append(f"feature {r['feature']} PSI {r['psi']:.3f} > {alert}")
    if perf and ref_auc and perf["auc"] < ref_auc - max_auc_drop:
        alerts.append(f"AUC {perf['auc']:.3f} on period {perf['period']} is more than "
                      f"{max_auc_drop} below the test AUC {ref_auc:.3f}")

    out_dir = resolve(cfg["paths"].get("monitoring_dir", "highcost/reports/monitoring")) \
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"model_run": bundle.meta.get("run_id"), "period": period, "patients": int(len(X)),
              "mean_risk": float(scores.mean()), "reference_mean_risk": profile.get("scores", {}).get("mean"),
              "score_psi": score_psi, "performance": perf, "reference_test_auc": ref_auc,
              "alerts": alerts, "status": "ALERT" if alerts else "OK"}
    (out_dir / "monitor.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    drift.to_csv(out_dir / "feature_psi.csv", index=False)

    md = [f"# High-cost model monitoring — {datetime.now():%Y-%m-%d %H:%M}", "",
          f"Model run `{result['model_run']}` · period **{period}** · {len(X):,} patients", "",
          f"**Status: {result['status']}**", ""]
    md += [f"- {a}" for a in alerts] or ["- no alerts"]
    md += ["", "## Risk scores", "",
           f"Mean risk {result['mean_risk']:.3f} (reference {result['reference_mean_risk'] or float('nan'):.3f}), "
           f"PSI {score_psi if score_psi is not None else float('nan'):.3f} ({status(score_psi, warn, alert)})", "",
           "## Accuracy on the latest period with a known outcome", ""]
    if perf:
        md += [f"Period {perf['period']}: AUC {perf['auc']:.3f} (test at training: "
               f"{ref_auc if ref_auc is not None else float('nan'):.3f}), PR-AUC {perf['pr_auc']:.3f}, "
               f"precision {perf['precision']:.3f}, recall {perf['recall']:.3f} at threshold {perf['threshold']:.2f}"]
    else:
        md += ["Not available yet (the following period is not fully observed in this data)."]
    md += ["", f"## Feature drift (top {top_n} by model importance)", "",
           "| Feature | Importance | PSI | Status |", "|---|---|---|---|"]
    md += [f"| `{r.feature}` | {r.importance:.1f} | {r.psi:.3f} | {r.status} |" for r in top.itertuples()]
    md += ["", f"PSI: < {warn} stable, {warn}–{alert} watch, > {alert} drift. All features: feature_psi.csv"]
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _log(f"{result['status']} ({len(alerts)} alerts) -> {out_dir / 'report.md'}")
    return out_dir, result


def main() -> None:
    from .data import load_visits

    ap = argparse.ArgumentParser(description="Check data drift and accuracy of the high-cost model.")
    ap.add_argument("--input", default=None, help="visit parquet folder / .parquet / .csv (default: paths.visits)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--period", type=int, default=None, help="period to check (default: latest)")
    ap.add_argument("--sample-frac", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    frac = cfg["data"]["sample_frac"] if args.sample_frac is None else args.sample_frac
    visits = load_visits(resolve(args.input or cfg["paths"]["visits"]), frac, cfg["data"]["seed"])
    _, result = monitor(cfg, visits, args.model_dir, args.period)
    sys.exit(1 if result["alerts"] else 0)


if __name__ == "__main__":
    main()
