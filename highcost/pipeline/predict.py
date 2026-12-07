"""PHASE 2 — inference: visits of one or more patients -> next-period high-cost risk.

    python -m highcost.pipeline.predict --input visits.csv --output predictions.csv

For each patient, the score is for the calendar period AFTER their latest period in
the input. Scores are calibrated probabilities when the model has a calibration in
model_meta.json (models trained by train.py); the notebook model's scores are raw.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool

from .config import features_for_model, load_config, resolve
from .features import CCSR_CODE_RE, MRN, build_period_features, to_model_matrix
from .metrics import apply_calibration
from .registry import CAT_FILE, FEATURES_FILE, META_FILE, MODEL_FILE, verify


@dataclass
class ModelBundle:
    """Everything phase 1 hands to phase 2."""
    model: CatBoostClassifier
    feature_cols: list[str]
    cat_idx: list[int]
    meta: dict = field(default_factory=dict)
    model_dir: Path | None = None

    @property
    def cat_cols(self) -> list[str]:
        return [self.feature_cols[i] for i in self.cat_idx]

    @property
    def ccsr_codes(self) -> list[str]:
        codes = self.meta.get("features", {}).get("ccsr_codes")
        return codes if codes else [c for c in self.feature_cols if CCSR_CODE_RE.match(c)]

    def threshold(self, default: float = 0.5) -> float:
        return float(self.meta.get("threshold", default))

    @property
    def calibration(self) -> dict | None:
        return self.meta.get("calibration") or None


def load_bundle(model_dir: str | Path) -> ModelBundle:
    model_dir = resolve(model_dir)
    model_path = model_dir / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Copy catboost_model.cbm from the server "
            f"or run: python -m highcost.pipeline.train --promote")
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    feature_cols = list(joblib.load(model_dir / FEATURES_FILE))
    cat_idx = [int(i) for i in joblib.load(model_dir / CAT_FILE)]
    meta_path = model_dir / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    verify(model_dir, meta)
    if model.feature_names_ and list(model.feature_names_) != feature_cols:
        raise ValueError(f"{FEATURES_FILE} does not match the features stored in {MODEL_FILE}")
    return ModelBundle(model, feature_cols, cat_idx, meta, model_dir)


class HighCostPredictor:
    def __init__(self, bundle: ModelBundle, cfg: dict):
        self.bundle = bundle
        self.cfg = cfg
        self.features_cfg = features_for_model(cfg, bundle.meta)
        self.threshold = bundle.threshold(cfg["predict"]["default_threshold"])

    @classmethod
    def from_config(cls, cfg: dict | None = None, model_dir: str | Path | None = None):
        cfg = cfg or load_config()
        return cls(load_bundle(model_dir or cfg["paths"]["model_dir"]), cfg)

    # -- features ----------------------------------------------------------
    def period_features(self, visits) -> pl.DataFrame:
        """All patient-periods with features (same code path as training)."""
        periods, _ = build_period_features(visits, self.features_cfg, ccsr_codes=self.bundle.ccsr_codes)
        return periods.sort([MRN, "PERIOD"])

    def matrix(self, periods: pl.DataFrame) -> pd.DataFrame:
        return to_model_matrix(periods, self.bundle.feature_cols, self.bundle.cat_cols)

    # -- scoring -----------------------------------------------------------
    @property
    def is_calibrated(self) -> bool:
        return self.bundle.calibration is not None

    def predict_proba(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        """Risk scores; calibrated probabilities when the model has a calibration."""
        raw = self.bundle.model.predict_proba(Pool(X, cat_features=self.bundle.cat_idx))[:, 1]
        return apply_calibration(raw, self.bundle.calibration) if calibrated else raw

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Per-feature contributions in log-odds of the RAW score (CatBoost's TreeSHAP).
        Calibration rescales log-odds by a constant factor, so the ranking and sign of
        the reasons are the same for the calibrated probability."""
        sv = self.bundle.model.get_feature_importance(
            Pool(X, cat_features=self.bundle.cat_idx), type="ShapValues")
        return sv[:, :-1], sv[:, -1]

    def predict(self, visits, threshold: float | None = None, top_reasons: int | None = None,
                ) -> pd.DataFrame:
        """One row per patient: risk for the period after the patient's latest period."""
        threshold = self.threshold if threshold is None else threshold
        top_reasons = top_reasons or self.cfg["predict"]["top_reasons"]

        periods = self.period_features(visits)
        latest = periods.group_by(MRN, maintain_order=True).agg(pl.all().last())
        X = self.matrix(latest)
        prob = self.predict_proba(X)
        contrib, _ = self.shap_values(X)

        out = pd.DataFrame({
            MRN: latest[MRN].to_list(),
            "latest_period": latest["PERIOD"].to_list(),
            "latest_period_start": latest["period_date"].to_list(),
            "latest_period_cost": latest["period_total_cost"].to_list(),
            "risk_probability": prob,
            "threshold": threshold,
            "high_cost_next_period": (prob >= threshold).astype(int),
        })
        out["top_reasons"] = [
            self._reasons(X.iloc[i], contrib[i], top_reasons) for i in range(len(X))]
        return out

    def _reasons(self, row: pd.Series, contrib: np.ndarray, k: int) -> str:
        order = np.argsort(-np.abs(contrib))[:k]
        parts = []
        for j in order:
            name, value = self.bundle.feature_cols[j], row.iloc[j]
            value = f"{value:,.0f}" if isinstance(value, (int, float, np.floating)) else value
            parts.append(f"{name}={value} ({contrib[j]:+.2f})")
        return "; ".join(parts)


def main() -> None:
    from .data import read_visit_file

    ap = argparse.ArgumentParser(description="Score next-period high-cost risk from visit data.")
    ap.add_argument("--input", required=True, help="visit file (.csv or .parquet) with REQUIRED_COLUMNS")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    predictor = HighCostPredictor.from_config(cfg, args.model_dir)
    visits = read_visit_file(args.input)
    preds = predictor.predict(visits, threshold=args.threshold)
    preds.to_csv(args.output, index=False)
    print(f"Scored {len(preds)} patients (threshold {predictor.threshold if args.threshold is None else args.threshold})"
          f" -> {args.output}")
    print(f"Flagged high-cost next period: {int(preds['high_cost_next_period'].sum())}")


if __name__ == "__main__":
    main()
