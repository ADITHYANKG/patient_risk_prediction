# Publishing ADITHYAN_ML to Bitbucket

**Goal:** a **private** Bitbucket repo that holds code, notebooks (without outputs), docs and result screenshots, and contains **no patient data**.

## What goes in and what stays out

| In git ✅ | Out of git ❌ (handled by `.gitignore`) |
|---|---|
| `*.ipynb` with **outputs stripped** | All `*.parquet` folders (~2.8 GB, PHI) |
| `*.py`, `*.md`, `README.md` | `onset_mapping.csv` (MRNs + onset dates) |
| Result screenshots `*.png` (reviewed: metrics/charts only) | `*.cbm`, `xgb_*model*.json`, other `*.pkl` (trained on PHI) |
| `feature_columns.pkl`, `cat_features.pkl` (column names) | `catboost_info/`, `hospital_ml_output*/` |

Expected repo size: about 5–10 MB.

---

## Step 0: clean up before the first commit (one time)

Git history is permanent. Anything committed once stays in history even if it's deleted later, so check these first.

1. **Notebook outputs contain patient IDs.** The saved outputs hold more than 2,000 MRN-like values (mostly in `disability_onsetdate_logic.ipynb`). They are removed automatically by the `nbstripout` filter in Step 2.
2. **Code cells hardcode real MRNs** as debug filters, e.g. `pl.col("PATIENT_MEDICAL_RECORD_NO") == <real MRN>`. `nbstripout` does **not** remove these. Replace them before committing:

   ```python
   import os
   DEBUG_MRN = int(os.getenv("DEBUG_MRN", "0"))   # set locally, never committed
   df.filter(pl.col("PATIENT_MEDICAL_RECORD_NO") == DEBUG_MRN)
   ```

   Cells involved:

   | Notebook | Cells |
   |---|---|
   | `disability_global_cutof_period.ipynb` | 2, 32, 35, 40, 48, 53, 54 |
   | `disability_global_cutof_period_2.ipynb` | 2, 33, 36, 41, 51, 58, 59 |
   | `disability_onsetdate_logic.ipynb` | 17, 45, 49, 81, 104, 105 |
   | `eda/notebooks/diag_eda.ipynb` | 5 |
   | `High_cost2.ipynb` | 17, 36, 39, 40 |
   | `High_cost_advanced.ipynb` | 18, 84, 87, 88 |
   | `highcost_global_cutof_period.ipynb` | 1, 5, 12, 27, 41, 44, 52, 53, 55, 56, 64, 65, 73 |
   | `main.ipynb` | 5, 6 |
   | `main_catboost_period_wise.ipynb` | 1, 27 |
   | `main_lighgbm.ipynb` | 5 |

   To re-check after editing:

   ```bash
   grep -rnE --include='*.ipynb' --include='*.py' '\b10[0-9]{8}\b' highcost disability eda
   ```

3. ~~`highcost/app/risk_simulator.py` hardcodes a real patient's feature row.~~ Done (Nov 2026): the app now uses synthetic patients or an uploaded file. The old version with the real row is still in git history (commit `e00545a`). If this repo will ever leave the company, rewrite that history or start a fresh repository.
4. **Get sign-off** from whoever owns the data (compliance / data owner) that the repo may live on Bitbucket, and confirm the workspace is company-managed.

---

## Step 1: create the Bitbucket repo

On bitbucket.org, go to **Create → Repository** and set:
- **Workspace / Project:** your team's.
- **Name:** `adithyan-ml` (or similar).
- **Access level:** ✅ **Private repository**.
- **Include a README / .gitignore:** **No**. Both already exist locally, and an initial remote commit would conflict.

## Step 2: set up git locally

Run from `e:\All ML\ADITHYAN_ML` in Git Bash:

```bash
git init -b main
git config user.name  "Your Name"
git config user.email "you@company.com"

# Strip notebook outputs automatically on every commit
pip install nbstripout
nbstripout --install --attributes .gitattributes   # writes .gitattributes (commit it)
```

## Step 3: dry-run check (do not skip)

```bash
git add -A
git status --short                              # review EVERY line
git status --short | grep -Ei 'parquet|csv|cbm|tfevents'   # must print nothing
git diff --cached --stat | tail -1              # total should be a few MB, not GB
git diff --cached -- '*.ipynb' | grep -cE '\b10[0-9]{8}\b' # should be 0 after Step 0
```

If anything sensitive shows up, run `git reset` and fix `.gitignore` or the file, then repeat.

## Step 4: first commit and push

```bash
git commit -m "Initial commit: high-cost and disability prediction notebooks (no data)"

# SSH (recommended). Add your public key under Bitbucket → Personal settings → SSH keys
git remote add origin git@bitbucket.org:<workspace>/adithyan-ml.git

# or HTTPS, using an Atlassian API token as the password (app passwords are retired):
# git remote add origin https://<username>@bitbucket.org/<workspace>/adithyan-ml.git

git push -u origin main
```

## Step 5: protect the repo (Bitbucket settings)

- **Branch restrictions on `main`:** no direct pushes and no force-push; changes go through pull requests with at least 1 approval.
- Keep **Repository settings → Repository details → Private** ticked.
- Optional: enable **secret scanning** if your plan has it.

---

## Day-to-day workflow

```bash
git checkout -b feature/fix-disability-window
# ... edit notebooks / code ...
git add -A && git status --short      # nbstripout strips outputs automatically
git commit -m "Anchor negative windows at random visit date"
git push -u origin feature/fix-disability-window
# open a Pull Request in Bitbucket → review → merge to main
```

Branch naming: `feature/…`, `fix/…`, `exp/<short-experiment-name>` for throwaway experiments.

## Where the non-git pieces live

| Item | Where |
|---|---|
| Parquet data, `onset_mapping.csv` | The approved data share. Document its path in README → Data |
| Trained models (`.cbm`, `.json`) | The approved model store or share. Record the version and training date in the PR that produced them |
| Results / metrics | Committed as `.md` + `.png` screenshots, or later via MLflow |

## If something sensitive gets pushed by mistake

1. Tell the data owner / security team immediately. Treat it as a potential data incident.
2. Make the repo inaccessible (restrict permissions) until it is cleaned.
3. Rewrite history with `git filter-repo --path <file> --invert-paths`, then force-push. Ask Atlassian support to run garbage collection so the old objects are actually removed.
4. Everyone with a clone must re-clone.
