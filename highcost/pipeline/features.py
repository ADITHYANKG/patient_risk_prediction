"""Feature engineering shared by training (phase 1) and inference (phase 2).

Both phases call the same functions, so a patient's features are computed
identically when the model is trained and when it is used. The logic
reproduces highcost/notebooks/highcost_global_cutof_period.ipynb, steps 1-5.

Flow:  visits -> standardize -> period id -> clean (drop duplicate rows, chronic 9 -> 0)
       -> CCSR flags -> patient x period aggregation -> history (lag) features
       -> [training only] next CALENDAR period target

Changes from the notebook (Dec 2026), on purpose:
  * exact duplicate visit rows are dropped (same values in every column read);
  * IS_CHRONIC_* code 9 ("unknown") counts as 0, not 9, in chronic1..5 and chronic_burden;
  * the target is the next CALENDAR period (no visit = $0, so target 0), not the next
    period that has a visit; labels whose next period is not fully observed are null.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

import pandas as pd
import polars as pl

MRN = "PATIENT_MEDICAL_RECORD_NO"
ADMIT = "PATIENT_ADMIT_DATE"
CCSR_COLS = [f"PATIENT_DIAG_CCSR_{i}" for i in range(1, 6)]
CHRONIC_COLS = [f"IS_CHRONIC_{i}" for i in range(1, 6)]

# Visit-level columns the pipeline needs (a subset of data/processed/adi_cost).
REQUIRED_COLUMNS = [
    MRN, ADMIT, "PATIENT_TOT_CHARGES", "LOS", "PATIENT_TYPE", "AGEATADMIT",
    "PATIENT_SEX", "ISMEDICARE", *CHRONIC_COLS, "IS_PRE", "HAS_MCC",
    "svc_group", "finclass_group", "dschg_group", *CCSR_COLS,
]

# Optional columns: read when present, used only to tell real duplicate rows apart
# (two visits identical in every required column but with different discharge dates
# are different visits).
DISCH = "PATIENT_DISCH_DATE"
DEDUP_EXTRA_COLUMNS = [DISCH]

_STRING_COLS = [MRN, "PATIENT_TYPE", "PATIENT_SEX", "svc_group", "finclass_group",
                "dschg_group", *CCSR_COLS]
_NUMERIC_COLS = {
    "PATIENT_TOT_CHARGES": pl.Float64,
    "LOS": pl.Float64,
    "AGEATADMIT": pl.Int64,
    "ISMEDICARE": pl.Int64,
    **{c: pl.Int64 for c in CHRONIC_COLS},
    "IS_PRE": pl.Int64,
    "HAS_MCC": pl.Int64,
}

CHRONIC_UNKNOWN = 9                                  # IS_CHRONIC_* code for "unknown"

CCSR_CODE_RE = re.compile(r"^[A-Za-z]{3}\d{3}$")   # e.g. CIR008; excludes "__MISSING__"
MISSING_CATEGORY = "MISSING"


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


# ---------------------------------------------------------------------------
# 1. Standardize + clean
# ---------------------------------------------------------------------------
def standardize_visits(visits: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    """Coerce a visit table from any source (parquet, CSV, app editor) to one schema."""
    if isinstance(visits, pd.DataFrame):
        visits = pl.from_pandas(visits)
    missing = [c for c in REQUIRED_COLUMNS if c not in visits.columns]
    if missing:
        raise ValueError(f"Visit data is missing required columns: {missing}")
    extra = [c for c in DEDUP_EXTRA_COLUMNS if c in visits.columns]

    return visits.select(
        [pl.col(c).cast(pl.Utf8) for c in _STRING_COLS]
        + [pl.col(c).cast(t, strict=False) for c, t in _NUMERIC_COLS.items()]
        + [_to_datetime(visits, c).alias(c) for c in (ADMIT, *extra)]
    ).select(REQUIRED_COLUMNS + extra)


def _to_datetime(visits: pl.DataFrame, col: str) -> pl.Expr:
    if visits.schema[col] == pl.Utf8:
        return pl.col(col).str.to_datetime(strict=False).cast(pl.Datetime("us"))
    return pl.col(col).cast(pl.Datetime("us"))


def add_period(df: pl.DataFrame, global_cutoff, period_months: int) -> pl.DataFrame:
    """Calendar period id: months since the global cutoff, in buckets of `period_months`."""
    cutoff = _as_date(global_cutoff)
    month_diff = (
        (pl.col(ADMIT).dt.year().cast(pl.Int64) - cutoff.year) * 12
        + (pl.col(ADMIT).dt.month().cast(pl.Int64) - cutoff.month)
    )
    return df.with_columns((month_diff // period_months).alias("PERIOD"))


def period_of(day, global_cutoff, period_months: int) -> int:
    """Period id of one date (same formula as add_period)."""
    d, cutoff = _as_date(day), _as_date(global_cutoff)
    return ((d.year - cutoff.year) * 12 + (d.month - cutoff.month)) // period_months


def period_end(period: int, global_cutoff, period_months: int) -> date:
    """Last calendar day of a period."""
    cutoff = _as_date(global_cutoff)
    months = cutoff.year * 12 + (cutoff.month - 1) + (period + 1) * period_months
    return date(months // 12, months % 12 + 1, 1) - timedelta(days=1)


def last_complete_period(data_end, global_cutoff, period_months: int) -> int:
    """Latest period whose every day is covered by data ending on `data_end`."""
    p = period_of(data_end, global_cutoff, period_months)
    return p if _as_date(data_end) >= period_end(p, global_cutoff, period_months) else p - 1


def clean_visits(df: pl.DataFrame) -> pl.DataFrame:
    """Drop exact duplicate rows and rows without MRN/admit date; chronic code 9
    (unknown) -> 0 so it is not counted as 9 chronic conditions."""
    return (
        df.unique(maintain_order=True)
        .with_columns(
            pl.col("PATIENT_TOT_CHARGES").fill_null(0),
            pl.col("LOS").cast(pl.Float64).fill_null(0),
            *[pl.when(pl.col(c) == CHRONIC_UNKNOWN).then(0).otherwise(pl.col(c)).alias(c)
              for c in CHRONIC_COLS],
        )
        .filter(pl.col(MRN).is_not_null() & pl.col(ADMIT).is_not_null())
        .with_columns(
            (pl.col("PATIENT_TYPE") == "IP").cast(pl.Int8).fill_null(0).alias("is_ip"),
            (pl.col("PATIENT_TYPE") == "OP").cast(pl.Int8).fill_null(0).alias("is_op"),
            (pl.col("PATIENT_TYPE") == "ED").cast(pl.Int8).fill_null(0).alias("is_ed"),
        )
    )


# ---------------------------------------------------------------------------
# 2. Diagnosis (CCSR) flags per patient-period
# ---------------------------------------------------------------------------
def select_top_ccsr(df: pl.DataFrame, top_n: int) -> list[str]:
    """Most frequent CCSR codes (training only). Invalid codes are dropped after the
    top-N cut, exactly as the notebook did, so a default run yields <= top_n codes."""
    counts = (
        _ccsr_long(df).group_by("ccsr").len()
        .sort(["len", "ccsr"], descending=[True, False])
        .head(top_n)
    )
    return [c for c in counts["ccsr"].to_list() if CCSR_CODE_RE.match(c)]


def _ccsr_long(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select([MRN, "PERIOD", *CCSR_COLS])
        .unpivot(index=[MRN, "PERIOD"], on=CCSR_COLS, variable_name="pos", value_name="ccsr")
        .drop_nulls("ccsr")
        .filter(pl.col("ccsr") != "")
    )


def ccsr_flags(df: pl.DataFrame, ccsr_codes: list[str]) -> pl.DataFrame:
    """One row per (patient, period); a 0/1 column per CCSR code in `ccsr_codes`."""
    long = _ccsr_long(df).filter(pl.col("ccsr").is_in(ccsr_codes))
    keys = df.select([MRN, "PERIOD"]).unique()
    if long.height == 0:
        flags = keys
    else:
        flags = (
            long.select([MRN, "PERIOD", "ccsr"]).unique()
            .with_columns(pl.lit(1, dtype=pl.Int8).alias("flag"))
            .pivot(on="ccsr", index=[MRN, "PERIOD"], values="flag", aggregate_function="max")
        )
    absent = [c for c in ccsr_codes if c not in flags.columns]
    return flags.with_columns([pl.lit(0, dtype=pl.Int8).alias(c) for c in absent])


# ---------------------------------------------------------------------------
# 3. Patient x period aggregation
# ---------------------------------------------------------------------------
def aggregate_periods(df: pl.DataFrame) -> pl.DataFrame:
    def mode(col: str) -> pl.Expr:
        # sort() makes ties deterministic (the notebook's mode().first() was not)
        return pl.col(col).drop_nulls().mode().sort().first()

    return df.group_by([MRN, "PERIOD"]).agg(
        pl.col(ADMIT).min().alias("period_date"),
        pl.col(ADMIT).max().alias("period_last_date"),
        pl.col("PATIENT_TOT_CHARGES").sum().alias("period_total_cost"),
        pl.col("LOS").sum().alias("los_sum"),
        pl.len().alias("num_visits"),
        pl.col("is_ip").sum().cast(pl.Int64).alias("ip_visits"),
        pl.col("is_op").sum().cast(pl.Int64).alias("op_visits"),
        pl.col("is_ed").sum().cast(pl.Int64).alias("ed_visits"),
        pl.col("AGEATADMIT").max().alias("age_max"),
        mode("PATIENT_SEX").alias("patient_sex"),
        pl.col("ISMEDICARE").max().alias("is_medicare"),
        *[pl.col(f"IS_CHRONIC_{i}").max().alias(f"chronic{i}") for i in range(1, 6)],
        pl.col("IS_PRE").max().alias("is_pre"),
        pl.col("HAS_MCC").max().alias("has_mcc"),
        mode("svc_group").alias("svc_group"),
        mode("finclass_group").alias("finclass_group"),
        mode("dschg_group").alias("dschg_group"),
    )


# ---------------------------------------------------------------------------
# 4. History features (only look BACKWARD: shift(1) excludes the current period)
# ---------------------------------------------------------------------------
HISTORY_FEATURES = [
    "cost_lag1", "cost_lag2", "cost_lag3", "cost_lag4",
    "cost_lag3_sum", "cost_lag6_sum", "cost_lag12_sum", "cost_lag3_mean",
    "visit_lag3_sum", "visit_lag6_sum", "visit_lag12_sum", "visit_lag3_mean",
    "los_lag3_sum", "los_lag6_sum", "los_lag3_mean",
    "chronic1_lag3_sum", "chronic2_lag3_sum", "chronic3_lag3_sum",
    "chronic4_lag3_sum", "chronic5_lag3_sum", "chronic1_lag6_sum",
    "cost_change_1", "cost_lag3_std",
]


def add_history_features(df: pl.DataFrame) -> pl.DataFrame:
    """Lags / rolling windows over a patient's earlier periods (periods with a visit).
    A window with fewer earlier periods than its size is null, then filled with 0."""
    cost, visits, los = pl.col("period_total_cost"), pl.col("num_visits"), pl.col("los_sum")

    def over(expr: pl.Expr) -> pl.Expr:
        return expr.over(MRN)

    df = df.sort([MRN, "PERIOD"]).with_columns(
        *[over(cost.shift(k)).alias(f"cost_lag{k}") for k in (1, 2, 3, 4)],
        over(cost.shift(1).rolling_sum(3)).alias("cost_lag3_sum"),
        over(cost.shift(1).rolling_sum(6)).alias("cost_lag6_sum"),
        over(cost.shift(1).rolling_sum(12)).alias("cost_lag12_sum"),
        over(cost.shift(1).rolling_mean(3)).alias("cost_lag3_mean"),
        over(visits.shift(1).rolling_sum(3)).alias("visit_lag3_sum"),
        over(visits.shift(1).rolling_sum(6)).alias("visit_lag6_sum"),
        over(visits.shift(1).rolling_sum(12)).alias("visit_lag12_sum"),
        over(visits.shift(1).rolling_mean(3)).alias("visit_lag3_mean"),
        over(los.shift(1).rolling_sum(3)).alias("los_lag3_sum"),
        over(los.shift(1).rolling_sum(6)).alias("los_lag6_sum"),
        over(los.shift(1).rolling_mean(3)).alias("los_lag3_mean"),
        *[over(pl.col(f"chronic{i}").shift(1).rolling_sum(3)).alias(f"chronic{i}_lag3_sum")
          for i in range(1, 6)],
        over(pl.col("chronic1").shift(1).rolling_sum(6)).alias("chronic1_lag6_sum"),
        over(cost.shift(1) - cost.shift(2)).alias("cost_change_1"),
        over(cost.shift(1).rolling_std(3)).alias("cost_lag3_std"),
        (cost / (visits + 1)).alias("cost_per_visit"),
    )
    df = df.with_columns([pl.col(c).fill_null(0) for c in HISTORY_FEATURES])
    floats = [c for c in HISTORY_FEATURES if df.schema[c].is_float()]
    return df.with_columns([pl.col(c).fill_nan(0) for c in floats])


# ---------------------------------------------------------------------------
# 5. Target (training only)
# ---------------------------------------------------------------------------
def add_target(df: pl.DataFrame, high_cost_threshold: float,
               last_labelled_period: int | None = None) -> pl.DataFrame:
    """target_high_cost = 1 if the patient's next CALENDAR period (PERIOD + 1) costs more
    than the threshold. No visits in that period = $0 = target 0, so patients who stop
    coming are kept as negatives instead of being dropped.

    The target is null when PERIOD + 1 is not fully observed: PERIOD + 1 must be
    <= last_complete (default: the latest period in `df`, i.e. it has no next period)."""
    last_complete = int(df["PERIOD"].max()) if last_labelled_period is None else last_labelled_period + 1
    nxt = df.select(MRN, (pl.col("PERIOD") - 1).alias("PERIOD"),
                    pl.col("period_total_cost").alias("future_1p_cost"))
    return (
        df.join(nxt, on=[MRN, "PERIOD"], how="left")
        .sort([MRN, "PERIOD"])
        .with_columns(pl.col("future_1p_cost").fill_null(0.0))
        .with_columns(
            pl.when(pl.col("PERIOD") + 1 <= last_complete)
            .then((pl.col("future_1p_cost") > high_cost_threshold).cast(pl.Int8))
            .otherwise(None)
            .alias("target_high_cost"))
    )


# ---------------------------------------------------------------------------
# Full builder + model matrix
# ---------------------------------------------------------------------------
def build_period_features(
    visits: pl.DataFrame | pd.DataFrame,
    features_cfg: dict,
    ccsr_codes: list[str] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Visits -> one feature row per (patient, period).

    Training passes ccsr_codes=None (top-N codes are picked from the data).
    Inference passes the model's own code list so the columns always match.
    """
    df = standardize_visits(visits)
    df = add_period(df, features_cfg["global_cutoff"], features_cfg["period_months"])
    df = clean_visits(df)
    if ccsr_codes is None:
        ccsr_codes = select_top_ccsr(df, features_cfg["top_n_ccsr"])

    periods = aggregate_periods(df).join(ccsr_flags(df, ccsr_codes), on=[MRN, "PERIOD"], how="left")
    periods = periods.with_columns(pl.col(ccsr_codes).fill_null(0)) if ccsr_codes else periods
    periods = periods.with_columns(
        sum(pl.col(f"chronic{i}") for i in range(1, 6)).alias("chronic_burden")
    )
    return add_history_features(periods), ccsr_codes


def feature_list(features_cfg: dict, ccsr_codes: list[str], available: list[str]) -> tuple[list[str], list[str]]:
    """(all feature columns in model order, categorical columns) present in the data."""
    cols = [*features_cfg["numerical"], *ccsr_codes, *features_cfg["categorical"]]
    cols = [c for c in cols if c in available]
    cats = [c for c in features_cfg["categorical"] if c in cols]
    return cols, cats


def to_model_matrix(df: pl.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Select model columns in the model's order. Numbers -> float32 (CatBoost's internal
    precision, half the memory of float64); categories -> strings."""
    exprs = []
    for c in feature_cols:
        if c in cat_cols:
            e = pl.col(c).cast(pl.Utf8).fill_null(MISSING_CATEGORY) if c in df.columns \
                else pl.lit(MISSING_CATEGORY)
        else:
            e = pl.col(c).cast(pl.Float32).fill_null(0) if c in df.columns else pl.lit(0.0, pl.Float32)
        exprs.append(e.alias(c))
    return df.select(exprs).to_pandas()
