"""PHASE 2 — High-cost risk simulator (Streamlit).

    streamlit run highcost/app/risk_simulator.py

Pick a synthetic demo patient or upload a visit file, edit the visits (what-if),
and the app recomputes every feature with the SAME code used in training
(highcost/pipeline/features.py), scores the next period, and explains the score.

Login and audit log: see highcost/app/auth.py (set HIGHCOST_REQUIRE_AUTH=1 on a server).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from highcost.app.auth import audit, require_login
from highcost.app.formatting import display_value
from highcost.pipeline.config import load_config
from highcost.pipeline.data import read_visit_file
from highcost.pipeline.features import MRN, REQUIRED_COLUMNS
from highcost.pipeline.predict import HighCostPredictor
from highcost.pipeline.synthetic import make_synthetic_visits

st.set_page_config(page_title="High-Cost Risk Simulator", page_icon="🏥", layout="wide")
user = require_login()


@st.cache_resource
def get_predictor() -> HighCostPredictor:
    return HighCostPredictor.from_config(load_config())


@st.cache_data
def synthetic_patient(seed: int, ccsr_codes: tuple[str, ...]) -> pd.DataFrame:
    return make_synthetic_visits(1, ccsr_codes=list(ccsr_codes), seed=seed).to_pandas()


@st.cache_data
def uploaded_visits(data: bytes, name: str) -> pd.DataFrame:
    import io
    return read_visit_file(io.BytesIO(data), name).to_pandas()


try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
bundle = predictor.bundle

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Model")
meta = bundle.meta
st.sidebar.caption(
    f"Run: {meta.get('run_id', 'n/a')}  \n"
    f"Features: {len(bundle.feature_cols)}  \n"
    f"Default threshold: {predictor.threshold:.2f} ({meta.get('threshold_source', 'config default')})  \n"
    f"Scores: {'calibrated probabilities' if predictor.is_calibrated else 'NOT calibrated (raw model score)'}")
if not predictor.is_calibrated:
    st.sidebar.warning("This model's scores are not calibrated: treat them as a ranking, "
                       "not as the chance of becoming high-cost. Retrain to calibrate.")
threshold = st.sidebar.slider("Decision threshold", 0.01, 0.95, round(float(predictor.threshold), 2), 0.01)

st.sidebar.header("Patient data")
source = st.sidebar.radio("Source", ["Synthetic demo patient", "Upload visit file"])
if source == "Synthetic demo patient":
    seed = st.sidebar.number_input("Demo patient #", min_value=0, max_value=10_000, value=4, step=1)
    visits = synthetic_patient(int(seed), tuple(bundle.ccsr_codes))
    key = f"syn-{seed}"
else:
    file = st.sidebar.file_uploader("Visits (.csv or .parquet)", type=["csv", "parquet"])
    st.sidebar.caption("Needs the columns listed in highcost/pipeline/features.py → REQUIRED_COLUMNS.")
    if file is None:
        st.info("Upload a visit file, or switch to a synthetic demo patient.")
        st.stop()
    all_visits = uploaded_visits(file.getvalue(), file.name)
    missing = [c for c in REQUIRED_COLUMNS if c not in all_visits.columns]
    if missing:
        st.error(f"File is missing columns: {missing}")
        st.stop()
    patient = st.sidebar.selectbox("Patient", sorted(all_visits[MRN].astype(str).unique()))
    visits = all_visits[all_visits[MRN].astype(str) == patient][REQUIRED_COLUMNS]
    key = f"up-{file.name}-{patient}"
    if st.session_state.get("_audit_file") != file.file_id:
        audit(user, "file_uploaded", patients=int(all_visits[MRN].nunique()), visits=len(all_visits))
        st.session_state["_audit_file"] = file.file_id
if st.session_state.get("_audit_key") != key:
    # no MRN / file name in the log: only the kind of patient and the visit count
    audit(user, "patient_viewed", source="synthetic" if key.startswith("syn-") else "upload",
          visits=len(visits))
    st.session_state["_audit_key"] = key

# ---------------------------------------------------------------- main
st.title("🏥 Next-period high-cost risk")
st.caption("Probability that this patient's NEXT 6-month period costs more than "
           f"${predictor.features_cfg['high_cost_threshold']:,.0f}, scored from their visit history.")

st.subheader("1 · Visit history (edit to run a what-if)")
st.caption("Change charges, add or delete visits. Lags, rolling sums, CCSR flags and "
           "all other features are recomputed from these rows.")
edited = st.data_editor(
    visits.sort_values("PATIENT_ADMIT_DATE").reset_index(drop=True),
    num_rows="dynamic", width="stretch", key=key, height=280,
    column_config={"PATIENT_TOT_CHARGES": st.column_config.NumberColumn("PATIENT_TOT_CHARGES", format="$%.0f"),
                   "PATIENT_TYPE": st.column_config.SelectboxColumn("PATIENT_TYPE", options=["OP", "ED", "IP"])},
)
edited = edited.dropna(subset=["PATIENT_ADMIT_DATE"])
if edited.empty:
    st.warning("No visits left — add at least one visit.")
    st.stop()
edited[MRN] = edited[MRN].fillna(visits[MRN].iloc[0])

try:
    result = predictor.predict(edited, threshold=threshold, top_reasons=10).iloc[0]
    periods = predictor.period_features(edited)
    X = predictor.matrix(periods.tail(1))
    contrib, base = predictor.shap_values(X)
except Exception as e:  # bad edits (e.g. text in a number column)
    st.error(f"Could not score these visits: {e}")
    st.stop()

prob = float(result["risk_probability"])
st.subheader("2 · Prediction")
c1, c2, c3 = st.columns(3)
c1.metric("Risk probability" + ("" if predictor.is_calibrated else " (uncalibrated score)"), f"{prob:.1%}")
c2.metric("Threshold", f"{threshold:.2f}")
c3.metric("Latest period cost", f"${result['latest_period_cost']:,.0f}")
st.progress(min(prob, 1.0))
if result["high_cost_next_period"]:
    st.error("HIGH-COST risk next period")
else:
    st.success("Not flagged as high-cost next period")

st.subheader("3 · Why (SHAP, log-odds)")
shap_df = (pd.DataFrame({"feature": bundle.feature_cols, "value": [display_value(v) for v in X.iloc[0]],
                         "contribution": contrib[0]})
           .assign(abs=lambda d: d["contribution"].abs()).sort_values("abs", ascending=False).head(12))
left, right = st.columns([3, 2])
left.bar_chart(shap_df.set_index("feature")["contribution"], horizontal=True)
right.dataframe(shap_df[["feature", "value", "contribution"]], hide_index=True, width="stretch")
st.caption("Positive = pushes risk up, negative = pushes risk down (relative to the average patient).")

with st.expander("Period history used for the features"):
    cols = ["PERIOD", "period_date", "period_total_cost", "num_visits", "ip_visits", "op_visits",
            "ed_visits", "los_sum", "cost_lag1", "cost_lag3_sum", "chronic_burden"]
    st.dataframe(periods.select(cols).to_pandas(), hide_index=True, width="stretch")

with st.expander("All model input features (latest period)"):
    search = st.text_input("Search feature")
    table = X.T.reset_index()
    table.columns = ["feature", "value"]
    table["value"] = table["value"].astype(str)
    if search:
        table = table[table["feature"].str.contains(search, case=False)]
    st.dataframe(table, hide_index=True, width="stretch", height=400)
