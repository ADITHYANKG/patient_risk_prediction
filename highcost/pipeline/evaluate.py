"""PHASE 1 (last step) — evaluate a trained model on the held-out TEST period.

    python -m highcost.pipeline.evaluate                          # production model
    python -m highcost.pipeline.evaluate --model-dir highcost/models/runs/<run_id>
    python -m highcost.pipeline.evaluate --sample-frac 0.05       # laptop

Writes highcost/reports/runs/<timestamp>/report.md + figures + metrics.json.
Figures contain aggregates only (no patient rows).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import load_config, resolve
from .data import load_visits
from .metrics import calibration_report, capacity_table, summarize, threshold_table
from .predict import HighCostPredictor
from .train import labelled_dataset, split_by_period


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _confusion_plot(s: dict, path) -> None:
    cm = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Oranges")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["actual 0", "actual 1"])
    ax.set_title(f"Test confusion matrix @ {s['threshold']:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _curves_plot(y, p, table, path) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].plot(rec, prec)
    axes[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    for col in ("precision", "recall", "f1"):
        axes[2].plot(table["threshold"], table[col], label=col)
    axes[2].set(title="Threshold trade-off (test)", xlabel="Threshold")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _reliability_plot(raw_table, cal_table, calibrated: bool, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.plot(raw_table["mean_predicted"], raw_table["observed_rate"], "o-", label="raw model score")
    if calibrated:
        ax.plot(cal_table["mean_predicted"], cal_table["observed_rate"], "o-", label="calibrated")
    ax.set(title="Reliability (test, 10 equal-size bins)", xlabel="Predicted risk",
           ylabel="Observed high-cost rate")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _shap_plot(predictor: HighCostPredictor, X, path, n: int, seed: int) -> list[tuple[str, float]]:
    if len(X) > n:
        X = X.sample(n, random_state=seed)
    contrib, _ = predictor.shap_values(X)
    mean_abs = np.abs(contrib).mean(axis=0)
    top = np.argsort(-mean_abs)[:20]
    names = [predictor.bundle.feature_cols[i] for i in top]
    try:
        import shap
        shap.summary_plot(contrib[:, top], X.iloc[:, top], feature_names=names, show=False, max_display=20)
        plt.gcf().set_size_inches(9, 7)
    except Exception:
        plt.figure(figsize=(9, 7))
        plt.barh(names[::-1], mean_abs[top][::-1])
        plt.xlabel("mean |SHAP| (log-odds)")
    plt.title(f"SHAP: top features (sample of {len(X):,} test rows)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
    return [(names[i], float(mean_abs[top][i])) for i in range(len(top))]


def evaluate(cfg: dict, model_dir=None, sample_frac: float | None = None, visits=None):
    sample_frac = cfg["data"]["sample_frac"] if sample_frac is None else sample_frac
    predictor = HighCostPredictor.from_config(cfg, model_dir)
    bundle = predictor.bundle
    out_dir = resolve(cfg["paths"]["reports_dir"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    if visits is None:
        _log(f"Loading visits (sample_frac={sample_frac})")
        visits = load_visits(resolve(cfg["paths"]["visits"]), sample_frac, cfg["data"]["seed"])
    eval_cfg = dict(cfg, features=predictor.features_cfg)
    labelled, _, window = labelled_dataset(visits, eval_cfg, ccsr_codes=bundle.ccsr_codes)
    del visits
    _, _, test, bounds = split_by_period(labelled, cfg["split"]["val_periods"], cfg["split"]["test_periods"])
    del labelled
    X = predictor.matrix(test)
    y = test["target_high_cost"].to_numpy()
    _log(f"Test period {bounds['test']}: {len(y):,} rows, positive rate {y.mean():.3f}")

    p = predictor.predict_proba(X)
    raw = predictor.predict_proba(X, calibrated=False)
    cal_raw, rel_raw = calibration_report(y, raw)
    cal, rel = calibration_report(y, p)
    thr = predictor.threshold
    main = summarize(y, p, thr)
    at_05 = summarize(y, p, 0.5)
    table = threshold_table(y, p, cfg["evaluate"]["threshold_grid"])
    capacity = capacity_table(y, p, cfg["evaluate"]["stakeholder_thresholds"])
    _log(f"TEST AUC {main['auc']:.3f}  PR-AUC {main['pr_auc']:.3f}  "
         f"@{thr}: precision {main['precision']:.3f} recall {main['recall']:.3f} F1 {main['f1']:.3f}")

    _confusion_plot(main, out_dir / "confusion_matrix.png")
    _curves_plot(y, p, table, out_dir / "curves.png")
    _reliability_plot(rel_raw, rel, predictor.is_calibrated, out_dir / "reliability.png")
    top = _shap_plot(predictor, X, out_dir / "shap_summary.png",
                     cfg["evaluate"]["shap_sample"], cfg["data"]["seed"])
    table.to_csv(out_dir / "threshold_table_test.csv", index=False)
    capacity.to_csv(out_dir / "threshold_options_test.csv", index=False)

    result = {"model_dir": str(bundle.model_dir), "model_run": bundle.meta.get("run_id", "(no model_meta.json)"),
              "sample_frac": sample_frac, "test_periods": bounds["test"], "label_window": window,
              "threshold": thr, "calibrated": predictor.is_calibrated,
              "test": main | cal, "test_at_0.5": at_05, "test_uncalibrated": cal_raw,
              "top_features": top}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    caveat = ("" if bundle.meta.get("threshold_source", "").startswith("best F1 on the validation")
              else "\n> ⚠️ This model's early stopping used this same test period (notebook model), "
                   "so these numbers are optimistic.\n")
    sample_note = "" if sample_frac >= 1 else f" — **{sample_frac:.0%} patient sample**"
    md = [f"# High-cost model evaluation — {datetime.now():%Y-%m-%d %H:%M}", "",
          f"Model: `{bundle.model_dir}` (run: {result['model_run']}){sample_note}", caveat,
          f"Test period {bounds['test']}: **{main['n']:,} patient-periods**, positive rate {main['base_rate']:.3f}", "",
          "| Metric | @ model threshold | @ 0.5 |", "|---|---|---|",
          f"| Threshold | {thr:.2f} | 0.50 |"]
    for k in ("auc", "pr_auc", "precision", "recall", "f1"):
        md.append(f"| {k} | {main[k]:.3f} | {at_05[k]:.3f} |")
    md += ["", f"Labels: next calendar period; data ends {window['data_end']}, so labels run up to "
           f"period {window['last_labelled_period']}.", "",
           "## Calibration", "",
           f"Scores are {'**calibrated** (Platt scaling on the validation period)' if predictor.is_calibrated else '**not calibrated** (raw model scores)'}. "
           f"Mean predicted risk {p.mean():.3f} vs actual rate {y.mean():.3f}.", "",
           "| | Brier | ECE |", "|---|---|---|",
           f"| raw score | {cal_raw['brier']:.4f} | {cal_raw['ece']:.3f} |"]
    if predictor.is_calibrated:
        md.append(f"| calibrated | {cal['brier']:.4f} | {cal['ece']:.3f} |")
    md += ["", "![reliability](reliability.png)", "",
           "## Choosing a threshold (for the business decision)", "",
           f"Per 1,000 patient-periods scored in the test window ({1000 * y.mean():.0f} of them actually become high-cost):", "",
           "| Threshold | Flagged | Correct flags | Precision | Recall (caught) | Missed |", "|---|---|---|---|---|---|"]
    md += [f"| {r.threshold:.2f} | {r.flagged_per_1000:.0f} | {r.correct_flags_per_1000:.0f} | {r.precision:.0%} | "
           f"{r.recall:.0%} | {r.missed_per_1000:.0f} |" for r in capacity.itertuples()]
    md += ["", "A lower threshold catches more high-cost patients but flags more who won't be. "
           "Pick the row that matches how many patients the care team can review and what a "
           "missed high-cost patient costs.", "",
           "![confusion](confusion_matrix.png)", "", "![curves](curves.png)", "",
           "![shap](shap_summary.png)", "", "## Top features (mean |SHAP|)", ""]
    md += [f"{i + 1}. `{n}` — {v:.3f}" for i, (n, v) in enumerate(top[:10])]
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _log(f"Report -> {out_dir / 'report.md'}")
    return out_dir, result


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a high-cost model on the test period.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None, help="default: production model (paths.model_dir)")
    ap.add_argument("--sample-frac", type=float, default=None)
    args = ap.parse_args()
    evaluate(load_config(args.config), args.model_dir, args.sample_frac)


if __name__ == "__main__":
    main()
