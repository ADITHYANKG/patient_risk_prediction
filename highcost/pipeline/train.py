"""PHASE 1 — training: historical visits -> features -> time split -> CatBoost -> artifacts.

    # server (full data)
    python -m highcost.pipeline.train
    # laptop (5% of patients)
    python -m highcost.pipeline.train --sample-frac 0.05

Each run is saved to highcost/models/runs/<run_id>/. The production model in
highcost/models/ is only replaced with --promote (the old one is backed up first).

Differences from the notebook (on purpose):
  * a validation period is held out; early stopping and the decision threshold use it,
    so the test period is only scored once at the end (the notebook used test for both);
  * svc_group is kept as a categorical feature (the notebook lost it to an alias bug).
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from .config import load_config, resolve, resolve_task_type
from .data import load_visits
from .features import MRN, add_target, build_period_features, feature_list, to_model_matrix
from .metrics import best_f1_threshold, summarize, threshold_table
from .predict import CAT_FILE, FEATURES_FILE, META_FILE, MODEL_FILE


def split_by_period(df: pl.DataFrame, val_periods: int, test_periods: int):
    """Time split counted back from the latest labelled period."""
    max_p = int(df["PERIOD"].max())
    test_start = max_p - test_periods + 1
    val_start = test_start - val_periods
    train = df.filter(pl.col("PERIOD") < val_start)
    val = df.filter((pl.col("PERIOD") >= val_start) & (pl.col("PERIOD") < test_start))
    test = df.filter(pl.col("PERIOD") >= test_start)
    bounds = {"train": f"< {val_start}", "val": f"{val_start}..{test_start - 1}", "test": f">= {test_start}"}
    return train, val, test, bounds


def labelled_dataset(visits, cfg: dict, ccsr_codes=None):
    periods, ccsr_codes = build_period_features(visits, cfg["features"], ccsr_codes)
    labelled = add_target(periods, cfg["features"]["high_cost_threshold"]).filter(
        pl.col("target_high_cost").is_not_null())
    return labelled, ccsr_codes


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _versions() -> dict:
    import catboost, pandas, sklearn
    return {"python": platform.python_version(), "catboost": catboost.__version__,
            "polars": pl.__version__, "pandas": pandas.__version__, "scikit-learn": sklearn.__version__}


def train(cfg: dict, sample_frac: float | None = None, run_name: str = "", promote: bool = False,
          visits=None) -> Path:
    sample_frac = cfg["data"]["sample_frac"] if sample_frac is None else sample_frac
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{run_name}" if run_name else "")
    run_dir = resolve(cfg["paths"]["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. data -------------------------------------------------------------
    if visits is None:
        _log(f"Loading visits from {cfg['paths']['visits']} (sample_frac={sample_frac})")
        visits = load_visits(resolve(cfg["paths"]["visits"]), sample_frac, cfg["data"]["seed"])
    n_visits = visits.height
    n_patients = visits[MRN].n_unique() if isinstance(visits, pl.DataFrame) else visits[MRN].nunique()
    _log(f"{n_visits:,} visits, {n_patients:,} patients")

    # 2. features + target ---------------------------------------------------
    labelled, ccsr_codes = labelled_dataset(visits, cfg)
    del visits
    _log(f"{labelled.height:,} labelled patient-periods, {len(ccsr_codes)} CCSR flags")

    # 3. split ----------------------------------------------------------------
    tr, va, te, bounds = split_by_period(labelled, cfg["split"]["val_periods"], cfg["split"]["test_periods"])
    del labelled
    feature_cols, cat_cols = feature_list(cfg["features"], ccsr_codes, tr.columns)
    cat_idx = [feature_cols.index(c) for c in cat_cols]
    X_tr, X_va, X_te = (to_model_matrix(d, feature_cols, cat_cols) for d in (tr, va, te))
    y_tr, y_va, y_te = (d["target_high_cost"].to_numpy() for d in (tr, va, te))
    sizes = {k: int(len(y)) for k, y in (("train", y_tr), ("val", y_va), ("test", y_te))}
    _log(f"Split by PERIOD {bounds} -> rows {sizes}; {len(feature_cols)} features")
    del tr, va, te
    if min(sizes.values()) == 0 or y_tr.sum() == 0:
        raise ValueError("A split is empty or has no positives; use more data (larger --sample-frac).")

    # 4. train ----------------------------------------------------------------
    m = cfg["model"]
    task_type = resolve_task_type(m.get("task_type", "auto"))
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = CatBoostClassifier(
        iterations=m["iterations"], learning_rate=m["learning_rate"], depth=m["depth"],
        eval_metric="AUC", custom_metric=["Precision"], scale_pos_weight=float(np.sqrt(pos_weight)),
        early_stopping_rounds=m["early_stopping_rounds"], random_seed=m["random_seed"],
        task_type=task_type, thread_count=m.get("thread_count", -1),
        train_dir=str(run_dir / "catboost_info"), verbose=100,
    )
    _log(f"Training CatBoost on {task_type} ...")
    model.fit(Pool(X_tr, y_tr, cat_features=cat_idx), eval_set=Pool(X_va, y_va, cat_features=cat_idx),
              use_best_model=True)

    # 5. threshold on VALIDATION, then score TEST once ------------------------
    p_va = model.predict_proba(Pool(X_va, cat_features=cat_idx))[:, 1]
    p_te = model.predict_proba(Pool(X_te, cat_features=cat_idx))[:, 1]
    table = threshold_table(y_va, p_va, cfg["evaluate"]["threshold_grid"])
    threshold = best_f1_threshold(table)
    metrics = {"val": summarize(y_va, p_va, threshold),
               "test": summarize(y_te, p_te, threshold),
               "test_at_0.5": summarize(y_te, p_te, 0.5)}
    t = metrics["test"]
    _log(f"Threshold {threshold} (best F1 on validation) -> TEST AUC {t['auc']:.3f}  "
         f"PR-AUC {t['pr_auc']:.3f}  precision {t['precision']:.3f}  recall {t['recall']:.3f}")

    # 6. artifacts ----------------------------------------------------------------
    model.save_model(str(run_dir / MODEL_FILE))
    joblib.dump(feature_cols, run_dir / FEATURES_FILE)
    joblib.dump(cat_idx, run_dir / CAT_FILE)
    table.to_csv(run_dir / "threshold_table_val.csv", index=False)
    meta = {
        "model_type": "catboost",
        "run_id": run_id,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": threshold,
        "threshold_source": "best F1 on the validation period",
        "features": {k: cfg["features"][k] for k in ("global_cutoff", "period_months", "high_cost_threshold")}
                    | {"ccsr_codes": ccsr_codes, "categorical": cat_cols},
        "data": {"source": cfg["paths"]["visits"], "sample_frac": sample_frac, "visits": n_visits,
                 "patients": int(n_patients), "split_periods": bounds, "rows": sizes},
        "params": {k: m[k] for k in ("iterations", "learning_rate", "depth", "early_stopping_rounds")}
                  | {"best_iteration": int(model.get_best_iteration() or 0), "task_type": task_type},
        "metrics": metrics,
        "library_versions": _versions(),
    }
    (run_dir / META_FILE).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(f"Saved run -> {run_dir}")

    if promote:
        promote_run(run_dir, resolve(cfg["paths"]["model_dir"]))
    return run_dir


def promote_run(run_dir: Path, model_dir: Path) -> None:
    """Copy a run's artifacts into the production model folder, backing up the old ones."""
    files = [MODEL_FILE, FEATURES_FILE, CAT_FILE, META_FILE]
    model_dir.mkdir(parents=True, exist_ok=True)
    existing = [f for f in files if (model_dir / f).exists()]
    if existing:
        backup = model_dir / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup.mkdir(parents=True)
        for f in existing:
            shutil.copy2(model_dir / f, backup / f)
        _log(f"Backed up current model -> {backup}")
    for f in files:
        shutil.copy2(run_dir / f, model_dir / f)
    _log(f"Promoted {run_dir.name} -> {model_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the next-period high-cost model.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--sample-frac", type=float, default=None, help="share of patients (laptop: 0.05)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--promote", action="store_true", help="make this run the production model")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.iterations:
        cfg["model"]["iterations"] = args.iterations
    train(cfg, args.sample_frac, args.run_name, args.promote)


if __name__ == "__main__":
    main()
