"""Feature logic on tiny hand-made data (no real patients)."""
import polars as pl
import pytest

from highcost.pipeline.config import load_config
from highcost.pipeline.features import (MRN, add_target, build_period_features, feature_list,
                                        to_model_matrix)
from highcost.pipeline.synthetic import make_synthetic_visits

CFG = load_config()
FEATS = CFG["features"]


def visit(mrn, admit, charges, ptype="OP", los=0, ccsr="CIR007"):
    return {MRN: mrn, "PATIENT_ADMIT_DATE": admit, "PATIENT_TOT_CHARGES": charges, "LOS": los,
            "PATIENT_TYPE": ptype, "AGEATADMIT": 60, "PATIENT_SEX": "F", "ISMEDICARE": 1,
            **{f"IS_CHRONIC_{i}": 1 if i == 1 else 0 for i in range(1, 6)}, "IS_PRE": 0, "HAS_MCC": 0,
            "svc_group": "Surgery", "finclass_group": "Medicare", "dschg_group": "Home",
            "PATIENT_DIAG_CCSR_1": ccsr, **{f"PATIENT_DIAG_CCSR_{i}": None for i in range(2, 6)}}


@pytest.fixture
def one_patient():
    # periods (6-month buckets from 2017-01-01): 2017-02 -> 0, 2017-08 -> 1, 2018-03 -> 2, 2018-09 -> 3
    return pl.DataFrame([
        visit("A", "2017-02-10", 100.0),
        visit("A", "2017-03-01", 50.0, ccsr="END002"),
        visit("A", "2017-08-05", 1000.0, ptype="IP", los=3),
        visit("A", "2018-03-01", 40000.0, ptype="ED"),
        visit("A", "2018-09-01", 10.0),
    ])


def build(visits, codes=("CIR007", "END002")):
    periods, _ = build_period_features(visits, FEATS, ccsr_codes=list(codes))
    return periods.sort([MRN, "PERIOD"])


def test_periods_and_aggregation(one_patient):
    p = build(one_patient)
    assert p["PERIOD"].to_list() == [0, 1, 2, 3]
    assert p["period_total_cost"].to_list() == [150.0, 1000.0, 40000.0, 10.0]
    assert p["num_visits"].to_list() == [2, 1, 1, 1]
    assert p["ip_visits"].to_list() == [0, 1, 0, 0]
    assert p["los_sum"].to_list() == [0.0, 3.0, 0.0, 0.0]
    assert p["CIR007"].to_list() == [1, 1, 1, 1]
    assert p["END002"].to_list() == [1, 0, 0, 0]


def test_history_features_look_backward_only(one_patient):
    p = build(one_patient)
    assert p["cost_lag1"].to_list() == [0.0, 150.0, 1000.0, 40000.0]
    assert p["cost_lag2"].to_list() == [0.0, 0.0, 150.0, 1000.0]
    # a 3-period window needs 3 earlier periods, otherwise 0 (as in the notebook)
    assert p["cost_lag3_sum"].to_list() == [0.0, 0.0, 0.0, 41150.0]
    assert p["cost_change_1"].to_list()[2] == 1000.0 - 150.0


def test_no_future_leakage(one_patient):
    """Changing a LATER visit must not change the features of an earlier period."""
    base = build(one_patient).filter(pl.col("PERIOD") == 1)
    changed = one_patient.with_columns(
        pl.when(pl.col("PATIENT_ADMIT_DATE") == "2018-03-01").then(999999.0)
        .otherwise(pl.col("PATIENT_TOT_CHARGES")).alias("PATIENT_TOT_CHARGES"))
    after = build(changed).filter(pl.col("PERIOD") == 1)
    cols = [c for c in base.columns if c not in ("period_date",)]
    assert base.select(cols).equals(after.select(cols))


def test_target_is_next_period_cost(one_patient):
    t = add_target(build(one_patient), 35000)
    assert t["target_high_cost"].to_list() == [0, 1, 0, None]


def test_model_matrix_matches_requested_columns():
    visits = make_synthetic_visits(5, seed=3)
    periods, codes = build_period_features(visits, FEATS)
    cols, cats = feature_list(FEATS, codes, periods.columns)
    X = to_model_matrix(periods, cols + ["NOT_A_COLUMN"], cats)
    assert list(X.columns) == cols + ["NOT_A_COLUMN"]
    assert (X["NOT_A_COLUMN"] == 0).all()
    assert X[cats].dtypes.map(lambda d: d == object).all()
