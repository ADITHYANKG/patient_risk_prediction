"""Calibration, drift (PSI) and model registry (no real patients)."""
import json

import numpy as np
import pandas as pd
import pytest

from highcost.pipeline.metrics import apply_calibration, calibration_report, capacity_table, fit_platt
from highcost.pipeline.monitor import build_profile, compare, psi
from highcost.pipeline.registry import MODEL_FILE, REGISTRY_FILE, promote, rollback, sha256, verify


def test_platt_fixes_overconfident_scores_and_keeps_ranking():
    rng = np.random.default_rng(0)
    y = rng.random(20000) < 0.1
    raw = np.clip(np.where(y, rng.beta(5, 3, y.size), rng.beta(3, 4, y.size)), 1e-3, 1 - 1e-3)
    cal = fit_platt(y, raw)
    p = apply_calibration(raw, cal)
    before, _ = calibration_report(y, raw)
    after, table = calibration_report(y, p)
    assert after["ece"] < before["ece"] / 3
    assert abs(p.mean() - y.mean()) < 0.01
    assert (np.argsort(raw, kind="stable") == np.argsort(p, kind="stable")).all()   # monotonic
    assert len(table) == 10
    assert np.array_equal(apply_calibration(raw, None), raw)


def test_capacity_table_counts_per_1000():
    y = np.array([1, 0, 0, 0] * 250)
    p = np.array([0.9, 0.8, 0.1, 0.1] * 250)
    row = capacity_table(y, p, [0.5]).iloc[0]
    assert row["flagged_per_1000"] == 500 and row["correct_flags_per_1000"] == 250
    assert row["precision"] == 0.5 and row["recall"] == 1.0 and row["missed_per_1000"] == 0


def test_psi_is_zero_for_same_data_and_large_for_shift():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"cost": rng.lognormal(8, 1, 50000), "sex": rng.choice(["F", "M"], 50000)})
    profile = build_profile(X, ["sex"], scores=rng.random(50000))
    same, score_psi = compare(profile, X, rng.random(50000))
    assert same["psi"].max() < 0.01 and score_psi < 0.01
    shifted = X.assign(cost=X["cost"] * 3, sex="F")
    drift, score_psi = compare(profile, shifted, rng.random(50000) ** 3)
    assert drift.set_index("feature")["psi"].min() > 0.25 and score_psi > 0.25
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def _fake_run(d, run_id, content):
    d.mkdir(parents=True)
    (d / MODEL_FILE).write_bytes(content)
    for f in ("feature_columns.pkl", "cat_features.pkl"):
        (d / f).write_bytes(b"x")
    (d / "model_meta.json").write_text(json.dumps({"run_id": run_id, "model_sha256": sha256(d / MODEL_FILE),
                                                   "metrics": {"test": {"auc": 0.8}}}))


def test_promote_logs_history_and_rollback_restores(tmp_path):
    prod = tmp_path / "prod"
    _fake_run(tmp_path / "r1", "r1", b"model-1")
    _fake_run(tmp_path / "r2", "r2", b"model-2")
    promote(tmp_path / "r1", prod)
    promote(tmp_path / "r2", prod)
    assert (prod / MODEL_FILE).read_bytes() == b"model-2"
    events = [json.loads(line) for line in (prod / REGISTRY_FILE).read_text().splitlines()]
    assert [e["run_id"] for e in events] == ["r1", "r2"] and events[1]["previous_backup"]
    rollback(prod)
    assert (prod / MODEL_FILE).read_bytes() == b"model-1"
    assert json.loads((prod / REGISTRY_FILE).read_text().splitlines()[-1])["to_run_id"] == "r1"


def test_tampered_model_is_refused(tmp_path):
    _fake_run(tmp_path / "r", "r", b"model")
    (tmp_path / "r" / MODEL_FILE).write_bytes(b"other model")
    meta = json.loads((tmp_path / "r" / "model_meta.json").read_text())
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path / "r", meta)
    with pytest.raises(ValueError):
        promote(tmp_path / "r", tmp_path / "prod")
