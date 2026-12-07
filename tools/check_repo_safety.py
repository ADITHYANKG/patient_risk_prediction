"""CI guard: fail if git tracks patient data, trained models or notebook outputs.

    python tools/check_repo_safety.py

Checks every file tracked by git (what a push would publish):
  * no data or model files (parquet, csv, xlsx, cbm, ...), except the
    allow-listed column-name pickles;
  * no notebook with saved outputs (outputs held patient identifiers before).
Exit code 1 lists the offending files.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_SUFFIXES = {".parquet", ".csv", ".tsv", ".xlsx", ".xls", ".feather", ".arrow", ".h5",
                    ".hdf5", ".sqlite", ".db", ".cbm", ".joblib", ".onnx", ".pkl", ".zip", ".7z", ".gz"}
ALLOWED = {"highcost/models/feature_columns.pkl", "highcost/models/cat_features.pkl"}
BLOCKED_NAMES = {".env", "secrets.toml"}


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [f for f in out.stdout.decode("utf-8").split("\0") if f]


def committed_notebook(path: str) -> dict | None:
    """The notebook as committed (the clean filter strips outputs only on commit)."""
    out = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True)
    if out.returncode != 0:           # new file, not committed yet: check the working copy
        text = (ROOT / path).read_text(encoding="utf-8")
    else:
        text = out.stdout.decode("utf-8")
    return json.loads(text) if text.strip() else {}     # empty file: no outputs


def main() -> int:
    problems = []
    for f in tracked_files():
        p = Path(f)
        if f in ALLOWED:
            continue
        if p.suffix.lower() in BLOCKED_SUFFIXES or p.name in BLOCKED_NAMES:
            problems.append(f"{f}: data/model/secret file must not be in git")
        elif p.suffix == ".ipynb":
            try:
                nb = committed_notebook(f)
            except (json.JSONDecodeError, OSError) as e:
                problems.append(f"{f}: cannot read notebook ({e})")
                continue
            n = sum(1 for c in nb.get("cells", []) if c.get("cell_type") == "code" and c.get("outputs"))
            if n:
                problems.append(f"{f}: {n} code cells have saved outputs (strip them; see BITBUCKET_PUSH.md)")
    if problems:
        print("Repository safety check FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"Repository safety check passed ({len(tracked_files())} tracked files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
