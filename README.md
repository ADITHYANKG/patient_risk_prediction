# ADITHYAN_ML — Patient Risk Prediction

Machine-learning experiments on hospital visit data (~15.6M visits, ~2.15M patients) for two prediction tasks:

| Project | Question | Latest notebook | Model |
|---|---|---|---|
| **HIGHCOST** | Will a patient's charges in the next 6-month period exceed $35K? | `highcost/notebooks/highcost_global_cutof_period.ipynb` | CatBoost (`catboost_model.cbm`) + Streamlit simulator |
| **DISABILITY** | Will a patient under 65 become disabled (Medicare-eligible / known onset date)? | `disability/notebooks/disability_onsetdate_logic.ipynb` | XGBoost (`xgb_disability_model.json`) |
| **EDA** | Data-quality checks on the visit data | `eda/notebooks/diag_eda.ipynb`, `eda/notebooks/Admit_disch.ipynb` | — |

> ⚠️ **Patient data is not in this repository and must never be committed.**
> The source data contains medical record numbers, dates of birth and visit dates. See [Data](#data).

---

## Repository layout

```
ADITHYAN_ML/
├── data/                                  # NOT in git — patient data (see Data)
│   ├── raw/visit_info_chronic_added_ccsr/
│   ├── processed/                         # adi_cost/, visit_info_filtered*_parquet/
│   └── reference/onset_mapping.csv
├── highcost/
│   ├── config.yaml                        # ★ all settings: paths, $35K target, periods, split, model params
│   ├── pipeline/                          # ★ the ML pipeline (Python package)
│   │   ├── features.py                    #   SHARED by both phases: visits → patient-period features
│   │   ├── data.py                        #   reads parquet/CSV; samples patients (laptop mode)
│   │   ├── train.py                       #   PHASE 1: features → time split → CatBoost → models/runs/<run>/
│   │   ├── evaluate.py                    #   PHASE 1: test metrics, plots, SHAP → reports/runs/<run>/
│   │   ├── predict.py                     #   PHASE 2: visits → risk + top reasons
│   │   ├── metrics.py                     #   threshold analysis helpers
│   │   └── synthetic.py                   #   fake visits (no real patients) for demos and tests
│   ├── app/risk_simulator.py              # PHASE 2: Streamlit app (edit visits → what-if → risk + SHAP)
│   ├── tests/                             # pytest: feature logic, no-leakage, train→predict, app
│   ├── notebooks/
│   │   ├── highcost_global_cutof_period.ipynb # original notebook the pipeline was extracted from
│   │   └── experiments/
│   │       ├── main.ipynb                     # v1: per-visit target (>$50K in next 183 days), CatBoost
│   │       ├── main_lighgbm.ipynb             # same target, LightGBM comparison
│   │       ├── High_cost2.ipynb               # DS 102 + patients active ≥2023; writes visit_info_filtered_parquet/
│   │       ├── High_cost_advanced.ipynb       # + ICU / transplant / age-bucket features
│   │       └── main_catboost_period_wise.ipynb# patient × 6-month period, target = next period >$50K
│   ├── models/                            # production model: catboost_model.cbm (not in git), feature_columns.pkl,
│   │   │                                  #   cat_features.pkl, model_meta.json (threshold, settings, metrics)
│   │   └── runs/                          # every training run (not in git); promote one with --promote
│   └── reports/                           # result_*.md + screenshots; runs/ = generated reports (not in git)
├── disability/
│   ├── notebooks/
│   │   ├── disability_onsetdate_logic.ipynb   # ★ latest: onset-date / 180-day window, XGBoost
│   │   └── experiments/
│   │       ├── disability_global_cutof_period.ipynb    # v1: next-period Medicare<65 flag, CatBoost
│   │       └── disability_global_cutof_period_2.ipynb  # v2: BROKEN (label bug, see Known issues)
│   ├── models/                            # xgb_disability_model.json (not in git)
│   └── reports/                           # onset_disability_results.md + screenshots
├── eda/notebooks/
│   ├── diag_eda.ipynb                     # missing-diagnosis analysis
│   └── Admit_disch.ipynb                  # admit/discharge date quality checks
├── tools/
│   ├── strip_notebook_outputs.py          # git filter: strips notebook outputs on commit
│   └── converter.py                       # .ipynb → .py converter utility
├── archive/disability_prediction_model_hhc/  # earlier project (02_clean_visit_info, research notebooks); not maintained
├── README.md
├── BITBUCKET_PUSH.md                      # how to publish this repo safely
└── .gitignore
```

Notebooks use paths relative to their own folder (e.g. `../../data/processed/adi_cost`), so start Jupyter from the repo root and open them in place.

---

## Data

Data lives **outside git**. Place parquet folders at these paths (relative to the repo root) before running notebooks:

| Path | Rows | Cols | Description |
|---|---|---|---|
| `data/raw/visit_info_chronic_added_ccsr/` | 15.65M | 50 | Base visit table: IDs, admit/discharge, LOS, ICD-10 dx 1–5, CCSR 1–5, chronic flags 1–5, charges, payer, sex, age, `PERIOD` |
| `data/processed/visit_info_filtered_parquet/` | 10.0M | 50 | Output of `High_cost2.ipynb` |
| `data/processed/visit_info_filtered_advanced_features_102_parquet/` | 10.0M | 65 | Output of `High_cost_advanced.ipynb` |
| `data/processed/adi_cost/` | 12.26M | 65 | Enriched table (DRG/MDC, MCC/CC, surgical/medical counts, grouped categoricals). **Produced outside this repo**; used by both latest notebooks |
| `data/reference/onset_mapping.csv` | 74K | 2 | `Patient_Medical_Record_No`, `ONSET_DATE` (1,454 unique patients) |

Ask the project owner for access to the data location.

---

## Setup

The models were trained on a remote server in the conda env **`disabledML`** (Python 3.10). Recreate it anywhere with:

```bash
conda env create -f environment.yml     # creates "disabledML" with requirements.txt
conda activate disabledML
```

Run every command below **from the repository root**.

## High-cost project: how it runs

```
 PHASE 1 · TRAINING (server, or laptop on a sample)        PHASE 2 · INFERENCE (laptop is enough)
 data/processed/adi_cost                                    visits of a patient (CSV / parquet / app)
   → features.py (shared) → time split                        → features.py (same code)
   → train.py → evaluate.py                                    → predict.py → risk + SHAP reasons
   → highcost/models/runs/<run>/  ──(--promote)──► highcost/models/ ──► app/risk_simulator.py
```

| Step | Command | Where |
|---|---|---|
| Train (full data) | `python -m highcost.pipeline.train` | server |
| Train (laptop) | `python -m highcost.pipeline.train --sample-frac 0.05` (≈2 min, 16 GB RAM) | laptop |
| Make a run the production model | add `--promote` (old model is backed up to `models/backups/`) | either |
| Evaluate on the test period | `python -m highcost.pipeline.evaluate [--model-dir highcost/models/runs/<run>] [--sample-frac 0.05]` | either |
| Score patients from a file | `python -m highcost.pipeline.predict --input visits.csv --output predictions.csv` | laptop |
| App (what-if simulator) | `streamlit run highcost/app/risk_simulator.py` | laptop |
| Demo data (no real patients) | `python -m highcost.pipeline.synthetic --patients 200 --out data/sample/synthetic_visits.csv` | laptop |
| Tests | `python -m pytest` | either |

- **The app and predict** need `highcost/models/catboost_model.cbm`. It's not in git, so copy it from the server or secure storage.
- **The app's default mode** uses synthetic patients, so it can be demoed without patient data.
- **Changing settings:** edit [highcost/config.yaml](highcost/config.yaml), not the code. `task_type: auto` uses a GPU when CatBoost finds one, otherwise the CPU.
- **Feature consistency:** inference always uses the model's own settings from `model_meta.json` (period anchor, CCSR codes, threshold), so features match how that model was trained.

**Pipeline vs. the notebook.** The pipeline reproduces the notebook's features. The server model scored through it gets test AUC 0.776 / 0.784 / 0.788 on three 5% patient samples, against 0.788 in the notebook. Two changes are deliberate:
1. **Validation period:** a validation period is held out for early stopping and the threshold, so the test period is scored only once.
2. **`svc_group`:** it is kept as a feature. The notebook lost it to the alias bug.

The disability project still runs from its notebooks (it needs `device="cuda"` → `"cpu"` on machines without an NVIDIA GPU).

---

## Results (as reported in the notebooks)

| Model | Test AUC | Test PR-AUC | Notes |
|---|---|---|---|
| HIGHCOST `main` (per-visit, >$50K) | 0.857 | 0.649 | |
| HIGHCOST `High_cost2` | 0.842 | 0.628 | |
| HIGHCOST `High_cost_advanced` | 0.840 | 0.63 | |
| HIGHCOST `main_catboost_period_wise` | 0.783 | 0.490 | |
| **HIGHCOST `highcost_global_cutof_period`** (deployed) | **0.788** | **0.477** | best F1 0.467 @ 0.45 |
| DISABILITY `global_cutof_period` v1 | 0.928 | 0.435 | label ≈ age rule, see issues |
| **DISABILITY `onsetdate_logic`** | **0.825** | **0.141** | baseline 0.033 (4.2× lift) |

The rows use different targets, units and test windows, so they are **not directly comparable**. All figures are **optimistic**, because the test set was used for early stopping and threshold selection (see below).

---

## Known issues (from code review, Nov 2026)

**All notebooks**
- The test set is used as `eval_set` for early stopping, and thresholds are tuned on it. A separate time-based validation split is needed.
- Absolute paths (`C:\hospital_ml_output`, `C:\ADITHYAN_ML\...`) and GPU-only settings.
- Several notebooks were executed out of order, so saved outputs don't match the code.
- 145K exact duplicate visits (same MRN, admit and discharge) are never removed.

**HIGHCOST**
- "Next period" means the next period *with a visit*, not the next calendar period, and rows with no later visit are dropped.
- `chronic_burden` sums chronic codes including `9` (unknown) in the latest notebook.
- In the latest notebook, `svc_group` is overwritten by mistake (`alias("fin_class")`) and dropped, which loses the ICU/transplant signal. *(Fixed in `highcost/pipeline`; the current server model still lacks it until retrained.)*
- `High_cost2` / `High_cost_advanced` keep only patients active from 2023 on (selection on the future). History features are built separately in train and test.
- `risk_simulator.py`: *rewritten (Nov 2026).* It now recomputes every feature from editable visits through the shared pipeline, so the stale-derived-feature and ED-visit bugs are gone. It also no longer contains a real patient's row. Still open: the threshold is applied to uncalibrated probabilities.

**DISABILITY**
- In `onsetdate_logic`, negatives use the 180-day window before their *last* visit, while positives use the window before onset. This timing difference can leak the label. `finclass_group` (payer) is still a feature.
- `global_cutof_period_2` is broken: the label code removes every positive, training fails, and the shown outputs are stale.
- v1: the label is close to "Medicare and under 65" while age is a feature, and train labels come from the test period.

---

## Data privacy rules for contributors

1. Never commit data files, extracts, or screenshots showing patient rows.
2. Strip notebook outputs before committing (`nbstripout` is set up as a git filter; see `BITBUCKET_PUSH.md`).
3. Don't hardcode real MRNs in code. Use a variable loaded from an untracked config, e.g. `DEBUG_MRN = os.getenv("DEBUG_MRN")`.
4. The repository must stay **private**.
