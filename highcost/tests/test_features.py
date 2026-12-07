"""Feature logic on tiny hand-made data (no real patients)."""
import polars as pl
import pytest

from highcost.pipeline.config import load_config
from highcost.pipeline.features import (MRN, add_target, build_period_features, feature_list,
                                        last_complete_period, to_model_matrix)
from highcost.pipeline.train import label_window
from highcost.pipeline.synthetic import make_synthetic_visits

CFG = load_config()
FEATS = CFG["features"]


def visit(mrn, admit, charges, ptype="OP", los=0, ccsr="CIR007", chronic=(1, 0, 0, 0, 0)):
    return {MRN: mrn, "PATIENT_ADMIT_DATE": admit, "PATIENT_TOT_CHARGES": charges, "LOS": los,
            "PATIENT_TYPE": ptype, "AGEATADMIT": 60, "PATIENT_SEX": "F", "ISMEDICARE": 1,
            **{f"IS_CHRONIC_{i}": chronic[i - 1] for i in range(1, 6)}, "IS_PRE": 0, "HAS_MCC": 0,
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


def test_target_uses_next_calendar_period_not_next_visit():
    """Period 0 is followed by an EMPTY period 1, so its target is 0 ($0), even though
    the patient's next visit (period 2) is expensive. The notebook would have said 1."""
    visits = pl.DataFrame([visit("B", "2017-02-01", 100.0), visit("B", "2018-02-01", 50000.0),
                           visit("C", "2017-02-01", 100.0)])        # C never comes back
    t = add_target(build(visits), 35000, last_labelled_period=1).sort([MRN, "PERIOD"])
    assert t.select(MRN, "PERIOD", "target_high_cost").rows() == [("B", 0, 0), ("B", 2, None), ("C", 0, 0)]


def test_target_is_null_when_next_period_not_observed(one_patient):
    t = add_target(build(one_patient), 35000, last_labelled_period=1)
    assert t["target_high_cost"].to_list() == [0, 1, None, None]


def test_label_window_needs_a_complete_next_period(one_patient):
    # cutoff 2017-01-01, 6-month periods; real data ends 2025-11-30 -> period 17 is not complete
    assert last_complete_period("2025-11-30", "2017-01-01", 6) == 16
    assert last_complete_period("2025-12-31", "2017-01-01", 6) == 17
    # one_patient's last visit 2018-09-01 is in period 3 (Jul-Dec 2018) -> complete up to 2
    w = label_window(build(one_patient), FEATS)
    assert (w["last_complete_period"], w["last_labelled_period"]) == (2, 1)
    assert label_window(build(one_patient), dict(FEATS, data_end="2018-12-31"))["last_labelled_period"] == 2


def test_exact_duplicate_rows_are_dropped_but_distinct_visits_kept():
    a = visit("D", "2017-02-10", 100.0)
    same_day_other_charge = visit("D", "2017-02-10", 300.0)
    p = build(pl.DataFrame([a, a, same_day_other_charge]))
    assert p["num_visits"].to_list() == [2]
    assert p["period_total_cost"].to_list() == [400.0]
    # identical except discharge date -> two different visits
    rows = [dict(a, PATIENT_DISCH_DATE="2017-02-10"), dict(a, PATIENT_DISCH_DATE="2017-02-12")]
    assert build(pl.DataFrame(rows))["num_visits"].to_list() == [2]


def test_chronic_unknown_code_9_counts_as_zero():
    visits = pl.DataFrame([visit("E", "2017-02-10", 100.0, chronic=(9, 1, 9, 0, 0))])
    p = build(visits)
    assert p.select("chronic1", "chronic2", "chronic3", "chronic_burden").row(0) == (0, 1, 0, 1)


def test_model_matrix_matches_requested_columns():
    visits = make_synthetic_visits(5, seed=3)
    periods, codes = build_period_features(visits, FEATS)
    cols, cats = feature_list(FEATS, codes, periods.columns)
    X = to_model_matrix(periods, cols + ["NOT_A_COLUMN"], cats)
    assert list(X.columns) == cols + ["NOT_A_COLUMN"]
    assert (X["NOT_A_COLUMN"] == 0).all()
    assert X[cats].dtypes.map(lambda d: d == object).all()
