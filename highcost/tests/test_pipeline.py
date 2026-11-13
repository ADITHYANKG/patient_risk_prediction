"""End-to-end: train on synthetic data -> load artifacts -> predict; plus the app."""
import copy
from pathlib import Path

import pytest

from highcost.pipeline.config import load_config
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
    cfg["model"].update(iterations=30, early_stopping_rounds=10, task_type="CPU")
    cfg["features"]["global_cutoff"] = "2021-01-01"
    return cfg


def test_train_then_predict_on_synthetic(tmp_cfg):
    visits = make_synthetic_visits(400, start="2021-01-01", end="2025-11-30", seed=11)
    run_dir = train(tmp_cfg, sample_frac=1.0, run_name="test", promote=True, visits=visits)

    for f in ("catboost_model.cbm", "feature_columns.pkl", "cat_features.pkl", "model_meta.json"):
        assert (run_dir / f).exists()
    bundle = load_bundle(tmp_cfg["paths"]["model_dir"])        # promoted copy
    assert "svc_group" in bundle.cat_cols
    assert 0.05 <= bundle.threshold() <= 0.95

    preds = HighCostPredictor(bundle, tmp_cfg).predict(make_synthetic_visits(10, seed=99))
    assert len(preds) == 10
    assert preds["risk_probability"].between(0, 1).all()
    assert preds["top_reasons"].str.len().gt(0).all()


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_real_model_scores_synthetic_patients():
    predictor = HighCostPredictor.from_config()
    assert len(predictor.bundle.feature_cols) == 241
    preds = predictor.predict(make_synthetic_visits(20, ccsr_codes=predictor.bundle.ccsr_codes, seed=5))
    assert len(preds) == 20
    assert preds["risk_probability"].between(0, 1).all()


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="server-trained model not present")
def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "highcost" / "app" / "risk_simulator.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert any("Risk probability" in m.label for m in at.metric)
