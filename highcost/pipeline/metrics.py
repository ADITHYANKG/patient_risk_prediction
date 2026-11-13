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
    rows = []
    for t in np.round(np.arange(start, stop, step), 4):
        s = summarize(y_true, prob, t)
        spec = s["tn"] / (s["tn"] + s["fp"]) if (s["tn"] + s["fp"]) else 0.0
        rows.append({"threshold": t, "precision": s["precision"], "recall": s["recall"],
                     "f1": s["f1"], "specificity": spec, "tp": s["tp"], "fp": s["fp"],
                     "tn": s["tn"], "fn": s["fn"]})
    return pd.DataFrame(rows)


def best_f1_threshold(table: pd.DataFrame) -> float:
    return float(table.loc[table["f1"].idxmax(), "threshold"])
