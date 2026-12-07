"""End-to-end: train on synthetic data -> load artifacts -> predict; plus the app."""
import copy
from pathlib import Path

import pytest

import json

from highcost.pipeline.config import load_config
from highcost.pipeline.monitor import monitor
from highcost.pipeline.predict import HighCostPredictor, load_bundle
from highcost.pipeline.synthetic import make_synthetic_visits
from highcost.pipeline.train import train

ROOT = Path(__file__).resolve().parents[2]
REAL_MODEL = ROOT / "highcost" / "models" / "catboost_model.cbm"


@pytest.fixture
def tmp_cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["paths"]["model_dir"] = str(tmp_path / "prod")
    cfg["paths"]["monitoring_dir"] = str(tmp_path / "monitoring")
    cfg["model"].update(iterations=30, early_stopping_rounds=10, task_type="CPU")
    cfg["features"]["global_cutoff"] = "2021-01-01"
    return cfg


def test_train_then_predict_on_synthetic(tmp_cfg):
    visits = make_synthetic_visits(400, start="2021-01-01", end="2025-11-30", seed=11)
    run_dir = train(tmp_cfg, sample_frac=1.0, run_name="test", promote=True, visits=visits)

    for f in ("catboost_model.cbm", "feature_columns.pkl", "cat_features.pkl", "model_meta.json",
              "reference_profile.json"):
        assert (run_dir / f).exists()
    bundle = load_bundle(tmp_cfg["paths"]["model_dir"])        # promoted copy
    assert "svc_group" in bundle.cat_cols
    assert 0.01 <= bundle.threshold() <= 0.95
    meta = bundle.meta
    assert meta["calibration"]["method"] == "platt" and len(meta["model_sha256"]) == 64
    # cutoff 2021-01-01: period 9 = Jul-Dec 2025 is not complete (data ends Nov 2025),
    # so period 8 is the last complete one and labels run up to period 7
    window = meta["data"]["label_window"]
    assert window["data_end"].startswith("2025-11")
    assert (window["last_complete_period"], window["last_labelled_period"]) == (8, 7)
    assert "brier" in meta["metrics"]["test"]
    history = (Path(tmp_cfg["paths"]["model_dir"]) / "registry.jsonl").read_text().splitlines()
    assert json.loads(history[-1])["run_id"] == run_dir.name

    preds = HighCostPredictor(bundle, tmp_cfg).predict(make_synthetic_visits(10, seed=99))
    assert len(preds) == 10
    assert preds["risk_probability"].between(0, 1).all()
    assert preds["top_reasons"].str.len().gt(0).all()

    out_dir, result = monitor(tmp_cfg, visits)
    assert result["period"] == 8                     # latest COMPLETE period
    assert result["score_psi"] is not None and result["performance"]["auc"] > 0.5
    assert (out_dir / "report.md").exists() and (out_dir / "feature_psi.csv").exists()


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_real_model_scores_synthetic_patients():
    predictor = HighCostPredictor.from_config()
    assert len(predictor.bundle.feature_cols) == 241
    preds = predictor.predict(make_synthetic_visits(20, ccsr_codes=predictor.bundle.ccsr_codes, seed=5))
    assert len(preds) == 20
    assert preds["risk_probability"].between(0, 1).all()


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_app_runs(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path)
    at.run()
    assert not at.exception, at.exception
    assert any("Risk probability" in m.label for m in at.metric)


def _app(monkeypatch, tmp_path, **env):
    from streamlit.testing.v1 import AppTest
    for k in ("HIGHCOST_AUTH", "HIGHCOST_APP_PASSWORD", "HIGHCOST_REQUIRE_AUTH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HIGHCOST_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(ROOT / "highcost" / "app" / "risk_simulator.py"), default_timeout=120)


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_app_password_login_and_audit(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, HIGHCOST_AUTH="password", HIGHCOST_APP_PASSWORD="s3cret")
    at.run()
    assert not at.metric                                   # nothing shown before login
    at.text_input[0].input("Dana")
    at.text_input[1].input("wrong")
    at.button[0].click().run()
    assert at.error and not at.metric
    at.text_input[1].input("s3cret")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("Risk probability" in m.label for m in at.metric)
    events = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [e["action"] for e in events] == ["login_failed", "login", "patient_viewed"]
    assert events[1]["user"] == "Dana"
    assert "SYN" not in (tmp_path / "audit.jsonl").read_text()     # no patient ids in the log


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_app_refuses_to_run_without_login_when_required(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, HIGHCOST_REQUIRE_AUTH="1")
    at.run()
    assert at.error and "Login is required" in at.error[0].value
    assert not at.metric



def test_feature_value_table_converts_to_arrow():
    """Regression: the app's SHAP table mixes numbers and categories ('M'). Streamlit
    converts it to Arrow, which raised ArrowInvalid. (AppTest does not do that
    conversion, so this is tested directly.)"""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    from highcost.app.formatting import display_value

    values = [np.float32(1566.09), np.float32(87.0), "M", 3, 0.5, "Medicare"]
    with pytest.raises(pa.ArrowInvalid):
        pa.Table.from_pandas(pd.DataFrame({"value": pd.Series(values, dtype=object)}))
    shown = [display_value(v) for v in values]
    pa.Table.from_pandas(pd.DataFrame({"value": shown}))
    assert shown == ["1,566.09", "87", "M", "3", "0.5", "Medicare"]
