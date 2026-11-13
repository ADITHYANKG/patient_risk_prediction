"""Load highcost/config.yaml and resolve paths against the repository root."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "highcost" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve(path: str | Path) -> Path:
    """Repo-relative path -> absolute path (absolute paths are returned unchanged)."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def features_for_model(cfg: dict, meta: dict | None) -> dict:
    """Feature settings for inference: the model's own settings (model_meta.json) win
    over config.yaml, so a model is always fed features built the way it was trained."""
    feats = copy.deepcopy(cfg["features"])
    if meta:
        for key in ("global_cutoff", "period_months", "high_cost_threshold"):
            if key in meta.get("features", {}):
                feats[key] = meta["features"][key]
    return feats


def resolve_task_type(task_type: str) -> str:
    if task_type and task_type.upper() != "AUTO":
        return task_type.upper()
    try:
        from catboost.utils import get_gpu_device_count
        return "GPU" if get_gpu_device_count() > 0 else "CPU"
    except Exception:
        return "CPU"
