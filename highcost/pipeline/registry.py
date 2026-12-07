"""Model versioning: which model is in production, where it came from, and how to undo.

    python -m highcost.pipeline.registry list                       # runs + production
    python -m highcost.pipeline.registry promote highcost/models/runs/<run_id>
    python -m highcost.pipeline.registry rollback                   # restore the last backup

* Every training run is a folder highcost/models/runs/<run_id>/ (model + meta + profile).
* model_meta.json records the model file's SHA-256, the git commit of the code, the
  config used and the data window, so a model can be traced to code + data + settings.
* Promoting copies a run into highcost/models/ (the old one goes to models/backups/)
  and appends a line to highcost/models/registry.jsonl. That file holds no patient
  data, so it is committed to git: it is the history of what went to production.
* load_bundle() refuses a model whose file does not match the recorded SHA-256.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .config import REPO_ROOT, load_config, resolve

MODEL_FILE = "catboost_model.cbm"
FEATURES_FILE = "feature_columns.pkl"
CAT_FILE = "cat_features.pkl"
META_FILE = "model_meta.json"
PROFILE_FILE = "reference_profile.json"
REQUIRED_FILES = [MODEL_FILE, FEATURES_FILE, CAT_FILE, META_FILE]
OPTIONAL_FILES = [PROFILE_FILE]
REGISTRY_FILE = "registry.jsonl"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def run(*args) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD") or None,
                "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
                "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except Exception:
        return {"commit": None, "branch": None, "dirty": None}


def verify(model_dir: Path, meta: dict) -> None:
    expected = meta.get("model_sha256")
    if expected and sha256(model_dir / MODEL_FILE) != expected:
        raise ValueError(f"{model_dir / MODEL_FILE} does not match the SHA-256 in {META_FILE}: "
                         "the model file was changed or belongs to another run.")


def _read_meta(d: Path) -> dict:
    p = d / META_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _copy_files(src: Path, dst: Path) -> None:
    for f in REQUIRED_FILES + OPTIONAL_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
        elif f in OPTIONAL_FILES and (dst / f).exists():
            (dst / f).unlink()      # don't leave another model's profile behind


def _log_event(model_dir: Path, event: dict) -> None:
    with open(model_dir / REGISTRY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=str) + "\n")


def promote(run_dir: str | Path, model_dir: str | Path, note: str = "") -> Path | None:
    """Copy a run into the production folder; back up the current model first."""
    run_dir, model_dir = resolve(run_dir), resolve(model_dir)
    missing = [f for f in REQUIRED_FILES if not (run_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir} is not a complete run (missing {missing})")
    meta = _read_meta(run_dir)
    verify(run_dir, meta)
    model_dir.mkdir(parents=True, exist_ok=True)

    backup = None
    if (model_dir / MODEL_FILE).exists():
        backup = model_dir / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup.mkdir(parents=True)
        _copy_files(model_dir, backup)
    _copy_files(run_dir, model_dir)

    test = meta.get("metrics", {}).get("test", {})
    _log_event(model_dir, {
        "event": "promote", "at": datetime.now().isoformat(timespec="seconds"),
        "by": getpass.getuser(), "run_id": meta.get("run_id", run_dir.name),
        "model_sha256": meta.get("model_sha256") or sha256(run_dir / MODEL_FILE),
        "git_commit": meta.get("git", {}).get("commit"),
        "sample_frac": meta.get("data", {}).get("sample_frac"),
        "test_auc": test.get("auc"), "test_pr_auc": test.get("pr_auc"),
        "threshold": meta.get("threshold"), "calibrated": bool(meta.get("calibration")),
        "previous_backup": str(backup.relative_to(model_dir)) if backup else None, "note": note,
    })
    print(f"Promoted {meta.get('run_id', run_dir.name)} -> {model_dir}"
          + (f" (previous model backed up to {backup})" if backup else ""))
    return backup


def rollback(model_dir: str | Path, backup: str | Path | None = None) -> None:
    """Restore a backup (default: the most recent) as the production model."""
    model_dir = resolve(model_dir)
    backups = sorted((model_dir / "backups").glob("*")) if (model_dir / "backups").exists() else []
    src = resolve(backup) if backup else (backups[-1] if backups else None)
    if src is None or not (src / MODEL_FILE).exists():
        raise FileNotFoundError(f"No backup to roll back to in {model_dir / 'backups'}")
    current = _read_meta(model_dir).get("run_id")
    _copy_files(src, model_dir)
    restored = _read_meta(model_dir)
    _log_event(model_dir, {"event": "rollback", "at": datetime.now().isoformat(timespec="seconds"),
                           "by": getpass.getuser(), "from_run_id": current,
                           "to_run_id": restored.get("run_id"), "backup": src.name})
    print(f"Rolled back {current} -> {restored.get('run_id')} (from {src})")


def list_runs(cfg: dict) -> None:
    model_dir, runs_dir = resolve(cfg["paths"]["model_dir"]), resolve(cfg["paths"]["runs_dir"])
    prod = _read_meta(model_dir)
    print(f"Production: {prod.get('run_id', '(none)')}  "
          f"test AUC {prod.get('metrics', {}).get('test', {}).get('auc', 'n/a')}  "
          f"threshold {prod.get('threshold', 'n/a')}  calibrated {bool(prod.get('calibration'))}\n")
    print(f"{'run_id':<40} {'sample':>6} {'test_auc':>8} {'pr_auc':>7} {'thr':>5}  git")
    for d in sorted(runs_dir.glob("*")) if runs_dir.exists() else []:
        m = _read_meta(d)
        if not m:
            continue
        t = m.get("metrics", {}).get("test", {})
        print(f"{m.get('run_id', d.name):<40} {m.get('data', {}).get('sample_frac', ''):>6} "
              f"{t.get('auc', float('nan')):>8.3f} {t.get('pr_auc', float('nan')):>7.3f} "
              f"{m.get('threshold', float('nan')):>5.2f}  {(m.get('git', {}).get('commit') or '')[:8]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="List, promote and roll back high-cost models.")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("promote")
    p.add_argument("run_dir")
    p.add_argument("--note", default="")
    r = sub.add_parser("rollback")
    r.add_argument("--backup", default=None, help="backup folder (default: the latest)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.cmd == "list":
        list_runs(cfg)
    elif args.cmd == "promote":
        promote(args.run_dir, cfg["paths"]["model_dir"], args.note)
    else:
        rollback(cfg["paths"]["model_dir"], args.backup)


if __name__ == "__main__":
    main()
