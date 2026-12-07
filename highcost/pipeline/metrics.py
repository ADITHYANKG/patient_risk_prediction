"""Classification metrics and threshold analysis shared by train and evaluate."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def summarize(y_true, prob, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "base_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "threshold": float(threshold),
        "auc": float(roc_auc_score(y_true, prob)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if both_classes else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def threshold_table(y_true, prob, grid=(0.05, 0.95, 0.05)) -> pd.DataFrame:
    start, stop, step = grid
    y_true, prob = np.asarray(y_true).astype(bool), np.asarray(prob)
    pos, neg = int(y_true.sum()), int((~y_true).sum())
    rows = []
    for t in np.round(np.arange(start, stop, step), 4):
        pred = prob >= t
        tp = int((pred & y_true).sum())
        fp = int(pred.sum()) - tp
        fn, tn = pos - tp, neg - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / pos if pos else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "precision": precision, "recall": recall, "f1": f1,
                     "specificity": tn / neg if neg else 0.0, "tp": tp, "fp": fp, "tn": tn, "fn": fn})
    return pd.DataFrame(rows)


def best_f1_threshold(table: pd.DataFrame) -> float:
    return float(table.loc[table["f1"].idxmax(), "threshold"])


# ---------------------------------------------------------------------------
# Probability calibration (Platt scaling on the model's log-odds)
# ---------------------------------------------------------------------------
# CatBoost is trained with scale_pos_weight, so its raw scores overstate risk.
# Platt scaling fits  p = sigmoid(a * logit(raw) + b)  on the VALIDATION period.
# It is monotonic, so it does not change AUC, PR-AUC or the ranking of patients;
# it only makes "30% risk" mean roughly 30 of 100 such patients become high-cost.
_EPS = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def fit_platt(y_true, raw_prob) -> dict:
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(raw_prob).reshape(-1, 1), np.asarray(y_true))
    return {"method": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def apply_calibration(raw_prob, calibration: dict | None) -> np.ndarray:
    raw_prob = np.asarray(raw_prob, dtype=float)
    if not calibration:
        return raw_prob
    if calibration.get("method") != "platt":
        raise ValueError(f"Unknown calibration method: {calibration.get('method')}")
    z = calibration["a"] * _logit(raw_prob) + calibration["b"]
    return 1.0 / (1.0 + np.exp(-z))


def calibration_report(y_true, prob, bins: int = 10) -> tuple[dict, pd.DataFrame]:
    """Brier score, expected calibration error (ECE) and a reliability table
    (bins of equal size by predicted risk: mean predicted vs observed rate)."""
    y_true, prob = np.asarray(y_true, dtype=float), np.asarray(prob, dtype=float)
    order = np.argsort(prob)
    rows = []
    for idx in np.array_split(order, bins):
        if len(idx):
            rows.append({"n": int(len(idx)), "mean_predicted": float(prob[idx].mean()),
                         "observed_rate": float(y_true[idx].mean())})
    table = pd.DataFrame(rows)
    ece = float((table["n"] * (table["mean_predicted"] - table["observed_rate"]).abs()).sum() / len(prob))
    return {"brier": float(np.mean((prob - y_true) ** 2)), "ece": ece}, table


def capacity_table(y_true, prob, thresholds) -> pd.DataFrame:
    """For stakeholders: at each threshold, how many patients get flagged per 1,000
    scored, what share of flags are right (precision) and what share of the real
    high-cost patients are caught (recall)."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    rows = []
    for t in thresholds:
        s = summarize(y_true, prob, t)
        flagged = s["tp"] + s["fp"]
        rows.append({"threshold": float(t),
                     "flagged_per_1000": 1000 * flagged / max(len(y_true), 1),
                     "precision": s["precision"], "recall": s["recall"], "f1": s["f1"],
                     "correct_flags_per_1000": 1000 * s["tp"] / max(len(y_true), 1),
                     "missed_per_1000": 1000 * s["fn"] / max(len(y_true), 1)})
    return pd.DataFrame(rows)
