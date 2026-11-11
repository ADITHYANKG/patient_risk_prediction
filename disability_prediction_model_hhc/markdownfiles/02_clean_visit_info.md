# 02_clean_visit_info.ipynb — Documentation

## Overview

This notebook is the **central data preparation pipeline** for the disability prediction project. It ingests raw visit records for two patient populations (non-awarded and awarded), cleans and standardizes them, engineers key features, merges them, and produces all downstream datasets used for model training.

- **Total Cells:** 421
- **Lines:** ~4,800
- **Output Datasets:** `visit_info_merged`, `period_info`, `train_df`, `period_info_high_cost`

---

## Data Flow Diagram

```
full_patient_parquet/non_awarded_chunks/*.parquet  ──┐
                                                      ├──► raw_visit_info       (ISAWARDED = 0)
full_patient_parquet/awarded_chunks/*.parquet      ──┘──► main_raw_visit_info  (ISAWARDED = 1)
                              │
                              ▼
                    [ CLEAN EACH SEPARATELY ]
                    - Column uppercase
                    - Strip whitespace
                    - Drop & recompute derived columns
                    - Compute AGEATADMIT
                    - Remove age outliers (< 0, > 120)
                    - Compute ISMEDICARE, ISMEDICAID
                    - Compute UNDER65_AT_ADMIT, DISABLED
                    - Compute PERIOD (6-month buckets)
                    - Assign DISABLED label (onset date logic for AWARDED=1)
                              │
                              ▼
                    [ ALIGN COLUMNS & MERGE ]
                    pd.concat([raw_visit_info, main_raw_visit_info])
                              │
                              ▼
                    [ POST-MERGE CLEANING ]
                    - Remove dots from ICD codes
                    - Empty strings → <NA>
                    - Invalid ICD format (starts with 2 letters) → <NA>
                              │
                              ▼
              data/parquet_files/visit_info_merged/*.parquet
                    (65 chunks, ~12.9M rows, visit-level)
                              │
                              ▼
                    [ PERIOD AGGREGATION — Polars ]
                    Group by (PATIENT_MEDICAL_RECORD_NO, PERIOD)
                    - Sum TOTAL_CHARGES
                    - Count visit types (IP, OP, ER)
                    - Collect ICD_CODES and DRG_CODES as lists
                    - Max DISABLED per period
                    - Derived: ICD/DRG diversity ratios, HIGH_HOSPITAL_CHARGES flag
                              │
                              ▼
              data/parquet_files/period_info/*.parquet
                    (25 chunks, period-level)
                              │
                 ─────────────┴─────────────
                 │                         │
                 ▼                         ▼
       [ DISABILITY LABEL CUTTING ]   [ HIGH-COST LABEL CUTTING ]
       - Drop always-disabled MRNs    - Drop always-high-cost MRNs
       - Drop oldest-period-disabled  - Drop oldest-period-high-cost
       - Mark DISABLED_NEXT_PERIOD=1  - Mark IS_HIGH_COST_NEXT_PERIOD=1
       - Cut rows at onset period     - Cut rows at first high-cost period
                 │                         │
                 ▼                         ▼
    data/parquet_files/train_df/   data/parquet_files/period_info_high_cost/
         (23 chunks)                    (22 chunks)
    Disability model training       High-cost model training
```

---

## Section-by-Section Breakdown

### Section 1 — Load & Clean Non-Awarded Patients (`ISAWARDED = 0`)

**Input:** `data/parquet_files/full_patient_parquet/non_awarded_chunks/*.parquet`

**Steps:**
1. Load all chunk parquet files using `glob` + `pd.concat`
2. Uppercase all column names
3. Drop raw SQL-computed columns (may contain errors):
   - `SSDI_CLAIM_FILED_DATE`, `SSN`, `AGEATADMIT`, `ISMEDICARE`, `ISMEDICAID`, `UNDER65_AT_ADMIT`, `DISABLED`, `ISAWARDED`
4. Recompute `AGEATADMIT` using birthday-adjusted year difference:
   ```python
   year_diff = admit_year - dob_year
   adjustment = 1 if birthday hasn't occurred yet in admit year else 0
   AGEATADMIT = year_diff - adjustment
   ```
5. **Remove entire patient** (all visits by MRN) if age `< 0` or age `> 120`
6. Recompute insurance flags:
   - `ISMEDICARE = 1` if insurance plan or financial class contains "medicare"
   - `ISMEDICAID = 1` if insurance plan or financial class contains "medicaid"
7. Recompute derived flags:
   - `UNDER65_AT_ADMIT = 1` where `AGEATADMIT < 65`
   - `DISABLED = 1` where `ISMEDICARE == 1 AND UNDER65_AT_ADMIT == 1`
   - `ISAWARDED = 0` (hardcoded)
   - `ISOPEN`: converted from `True/False` → `1/0`
8. Assign `PERIOD` — 6-month bucket from most recent admit date:
   ```python
   MOST_RECENT_ADMIT = max(PATIENT_ADMIT_DATE) per patient
   PERIOD = ((MOST_RECENT_ADMIT - PATIENT_ADMIT_DATE).days // 30) // 6
   # PERIOD 0 = most recent, higher = older
   ```
9. Drop `MOST_RECENT_ADMIT` helper column
10. EDA: analyze disabled patients by first vs. later periods

---

### Section 2 — Load & Clean Awarded Patients (`ISAWARDED = 1`)

**Input:** `data/parquet_files/full_patient_parquet/awarded_chunks/*.parquet`

**Steps:**
1. Load all awarded chunks into `main_raw_visit_info`
2. Uppercase all column names
3. Strip leading/trailing whitespace from all string columns
4. Recompute `AGEATADMIT` (same birthday-adjusted logic)
5. Assign `PERIOD` (same 6-month bucket logic)
6. Recompute `ISMEDICARE`, `ISMEDICAID`, `UNDER65_AT_ADMIT` flags
7. Replace `NaN/None/pd.NA` in flag columns with `0`, cast to `int`
8. Set `ISOPEN = 0` (all awarded patients are discharged)
9. Drop `SSN` column
10. Set `ISAWARDED = 1`

#### DISABLED Label Logic for Awarded Patients

Unlike non-awarded patients (where `DISABLED = Medicare + Under65`), awarded patients have a real `SSDI_APPROVED_ONSET_DATE_C`. The label is assigned using this date:

**Step A — Match onset date to a period:**
```python
ONSET_PERIOD = ((MOST_RECENT_ADMIT - SSDI_APPROVED_ONSET_DATE_C).days // 30) // 6
DISABLED = 1 where PERIOD == ONSET_PERIOD
```

**Step B — Fallback for patients with no exact period match:**
- If no visit falls exactly in the onset period, find the visit with the **smallest absolute day difference** to the onset date
- Mark `DISABLED = 1` for the entire period of that closest visit

**Important Notes:**
- If onset is **before** the earliest visit → oldest period (`max PERIOD`) gets `DISABLED = 1`
- If onset is **after** the most recent visit → data quality flag; these MRNs are excluded from transition-based training
- QA checks: counts MRNs where onset is before min admit, after max admit, equal to min/max admit

---

### Section 3 — Column Alignment & Merge

**Steps:**
1. Check that both DataFrames have identical columns and order
2. Add missing columns as `NaN`, drop extra columns
3. Reorder `main_raw_visit_info` columns to match `raw_visit_info`
4. Merge: `pd.concat([raw_visit_info, main_raw_visit_info], ignore_index=True)` → `raw_visit_info_merged`

---

### Section 4 — Post-Merge Diagnosis Code Cleaning

Applied to `PATIENT_DIAG_CODE_1` through `PATIENT_DIAG_CODE_5`:

| Step | Operation |
|------|-----------|
| 1 | Cast to `string` dtype |
| 2 | Strip leading/trailing whitespace |
| 3 | Remove dots (`I50.9` → `I509`) |
| 4 | Replace empty strings with `<NA>` |
| 5 | Replace codes starting with **2 alphabet letters** with `<NA>` (invalid ICD-10 format) |

---

### Section 5 — Save visit_info_merged

**Output:** `data/parquet_files/visit_info_merged/*.parquet`
- **65 chunks**, 200,000 rows each
- **~12.9M rows total**, visit-level
- Columns include: `PATIENT_MEDICAL_RECORD_NO`, `PERIOD`, `PATIENT_TYPE`, `PATIENT_DIAG_CODE_1–5`, `PATIENT_DRG_BILL_NO_1–4`, `PATIENT_TOT_CHARGES`, `AGEATADMIT`, `ISMEDICARE`, `ISMEDICAID`, `DISABLED`, `ISAWARDED`, etc.

---

### Section 6 — Period Aggregation (Polars)

**Input:** `visit_info_merged` (~12.9M visit rows)
**Tool:** Polars (fast columnar processing)

**Step 1 — Create visit type flags:**
- `IS_INPATIENT = 1` if `PATIENT_TYPE` contains "INPATIENT" or equals "IP"
- `IS_OUTPATIENT = 1` if contains "OUTPATIENT" or "OP"
- `IS_EMERGENCY = 1` if contains "EMERGENCY" or "ED"

**Step 2 — Aggregate by `(PATIENT_MEDICAL_RECORD_NO, PERIOD)`:**

| Output Column | Aggregation |
|---|---|
| `TOTAL_CHARGES` | Sum of `PATIENT_TOT_CHARGES` |
| `DISABLED` | Max (1 if any visit in period is disabled) |
| `TOTAL_VISITS` | Row count |
| `TOTAL_INPATIENT_VISITS` | Sum of `IS_INPATIENT` |
| `TOTAL_OUTPATIENT_VISITS` | Sum of `IS_OUTPATIENT` |
| `TOTAL_EMERGENCY_ROOM_VISITS` | Sum of `IS_EMERGENCY` |
| `TOTAL_OTHER_VISITS` | `TOTAL_VISITS - IP - OP - ER` |
| `ICD_CODES` | List of all ICD codes (with duplicates for frequency) |
| `DRG_CODES` | List of all DRG codes (with duplicates for frequency) |
| `HIGH_HOSPITAL_CHARGES` | 1 if `TOTAL_CHARGES > 50,000` |
| `TOTAL_ICD_CODE_COUNT` | Total ICD codes including duplicates |
| `UNIQUE_ICD_CODE_COUNT` | Unique ICD codes |
| `ICD_DIVERSITY_RATIO` | `UNIQUE / (TOTAL + 1)` |
| `TOTAL_DRG_CODE_COUNT` | Total DRG codes including duplicates |
| `UNIQUE_DRG_CODE_COUNT` | Unique DRG codes |
| `DRG_DIVERSITY_RATIO` | `UNIQUE / (TOTAL + 1)` |

**Output:** `data/parquet_files/period_info/*.parquet` (25 chunks, period-level)

Also adds:
- `IS_HIGH_COST = 1` where `TOTAL_CHARGES > 75,000`
- `DISABLED_NEXT_PERIOD` column (initialized to 0, assigned in next step)

---

### Section 7 — Training Dataset Creation: Disability (`train_df`)

**Input:** `period_info`
**Tool:** Polars

**Rules applied:**

| Rule | Action |
|------|--------|
| 1 | Drop MRNs where **all periods** have `DISABLED = 1` (no pre-disability history exists) |
| 2 | Drop MRNs where the **oldest period** (max PERIOD) has `DISABLED = 1` (disability predates observation window) |
| 3 | Find `FIRST_DISABLED_PERIOD = max(PERIOD where DISABLED == 1)` per MRN |
| 4 | Set `DISABLED_NEXT_PERIOD = 1` on the row where `PERIOD == FIRST_DISABLED_PERIOD + 1` |
| 5 | **Cut rows:** keep only `PERIOD > FIRST_DISABLED_PERIOD` (older history only — prevents leakage) |

**Output:** `data/parquet_files/train_df/*.parquet` (23 chunks)
- Class imbalance: ~430:1 (negative:positive)

---

### Section 8 — Training Dataset Creation: High-Cost (`period_info_high_cost`)

**Input:** `period_info`
**Same cutting logic as Section 7, but using `IS_HIGH_COST` flag instead of `DISABLED`:**

| Rule | Action |
|------|--------|
| 1 | Drop MRNs always high-cost |
| 2 | Drop MRNs where oldest period is high-cost |
| 3 | Find `FIRST_HIGH_COST_PERIOD` per MRN |
| 4 | Set `IS_HIGH_COST_NEXT_PERIOD = 1` at `FIRST_HIGH_COST_PERIOD + 1` |
| 5 | Cut rows at `PERIOD > FIRST_HIGH_COST_PERIOD` |

**Output:** `data/parquet_files/period_info_high_cost/*.parquet` (22 chunks)

---

## Output Datasets Summary

| Dataset | Path | Granularity | Rows (approx) | Key Columns |
|---------|------|-------------|----------------|-------------|
| `visit_info_merged` | `data/parquet_files/visit_info_merged/` | Per visit | ~12.9M | All raw visit columns + PERIOD, DISABLED, ISAWARDED |
| `period_info` | `data/parquet_files/period_info/` | Per patient-period | ~4–5M | TOTAL_CHARGES, ICD_CODES, DRG_CODES, DISABLED, IS_HIGH_COST |
| `train_df` | `data/parquet_files/train_df/` | Per patient-period (cut) | ~4–5M | Same as period_info + DISABLED_NEXT_PERIOD |
| `period_info_high_cost` | `data/parquet_files/period_info_high_cost/` | Per patient-period (cut) | ~4–5M | Same as period_info + IS_HIGH_COST_NEXT_PERIOD |

---

## Key Business Logic

### Disability Definition (ISAWARDED = 0)
> A patient is considered **disabled** in a period if they have **Medicare** insurance AND were **under 65** at admission. This is a proxy for disability-based Medicare eligibility (Medicare before 65 is only granted due to disability or ESRD).

### Disability Definition (ISAWARDED = 1)
> The `SSDI_APPROVED_ONSET_DATE_C` (official SSDI onset date) is used to pinpoint which 6-month period the patient transitioned to disabled. The period containing or closest to this date is labeled `DISABLED = 1`.

### Period Number Convention
> `PERIOD = 0` is the **most recent** 6-month window. Higher numbers represent **older** history. This means the model predicts: *"given the patient's history in period N, will they be disabled in period N-1 (the next period closer to present)?"*

### Leakage Prevention
> Rows at or after the disability/high-cost onset are cut entirely from the training set. Only history **older than** the onset period is kept as training data.

---

## Dependencies

| Dependency | Used For |
|---|---|
| `pandas` | Data loading, manipulation, merging |
| `polars` | Fast period aggregation (~12.9M rows) |
| `glob`, `os` | Parquet file discovery |
| `numpy` | Numeric operations |
| `openpyxl` | Debug Excel exports (commented out) |

---

## Notes

- Most heavy computation cells are **commented out** — they were run once and results saved to parquet
- The "ADITHYAN LOAD" section reloads saved parquets for continuation without rerunning the full pipeline
- All parquet outputs are saved in **200,000-row chunks** for memory efficiency
- ICD codes retain duplicates in the `ICD_CODES` list intentionally — frequency matters for model signal
