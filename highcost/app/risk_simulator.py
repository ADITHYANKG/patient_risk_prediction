from catboost import CatBoostClassifier, Pool
import pandas as pd
import streamlit as st
import pickle
from pathlib import Path

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

model = CatBoostClassifier()
model.load_model(str(MODEL_DIR / "catboost_model.cbm"))

with open(MODEL_DIR / "feature_columns.pkl", "rb") as f:
    feature_cols = pickle.load(f)
with open(MODEL_DIR / "cat_features.pkl", "rb") as f:
    categorical_features = pickle.load(f)

cat_idx = categorical_features
cat_cols = [feature_cols[i] for i in cat_idx]

# -------------------------------------------------
# BASELINE PATIENT
# -------------------------------------------------
raw_dict ={
    "period_total_cost": 9734.25,
    "num_visits": 3,
    "cost_lag1": 205.2,
    "cost_lag2": 9548.17,
    "cost_lag3": 284.73,
    "cost_lag4": 9215.6,
    "cost_lag3_sum": 10038.099999999993,
    "cost_lag6_sum": 38883.32,
    "cost_lag12_sum": 167741.00000000003,
    "cost_lag3_mean": 3346.033333333331,
    "cost_change_1": -9342.97,
    "cost_lag3_std": 5371.355106417104,
    "cost_per_visit": 2433.5625,
    "visit_lag3_sum": 4,
    "visit_lag6_sum": 7,
    "visit_lag12_sum": 20,
    "visit_lag3_mean": 1.3333333333333333,
    "los_sum": 3.0,
    "los_lag3_sum": 10.0,
    "los_lag6_sum": 31.0,
    "los_lag3_mean": 3.3333333333333335,
    "ip_visits": 0,
    "op_visits": 3,
    "ed_visits": 0,
    "age_max": 86,
    "chronic1": 1,
    "chronic2": 1,
    "chronic3": 0,
    "chronic4": 1,
    "chronic5": 9,
    "chronic_burden": 12,
    "chronic1_lag3_sum": 3,
    "chronic2_lag3_sum": 3,
    "chronic3_lag3_sum": 3,
    "chronic4_lag3_sum": 0,
    "chronic5_lag3_sum": 0,
    "chronic1_lag6_sum": 14,
    "is_pre": 0,
    "has_mcc": 0,
    "END002": 0,
    "END003": 0,
    "SYM014": 0,
    "FAC025": 1,
    "CIR008": 0,
    "RSP005": 0,
    "SYM007": 0,
    "RSP012": 0,
    "CIR032": 0,
    "END010": 0,
    "INJ031": 0,
    "FAC009": 0,
    "FAC014": 0,
    "MUS006": 0,
    "DIG019": 0,
    "BLD001": 0,
    "SYM016": 0,
    "CIR007": 0,
    "INJ027": 0,
    "FAC016": 0,
    "RSP002": 0,
    "SYM001": 0,
    "GEN017": 1,
    "CIR017": 0,
    "MUS038": 0,
    "DEN001": 0,
    "NVS010": 0,
    "SYM006": 0,
    "SYM010": 0,
    "SYM015": 0,
    "END015": 0,
    "GEN025": 0,
    "FAC008": 0,
    "MUS010": 0,
    "INF008": 0,
    "INJ005": 0,
    "FAC003": 0,
    "INJ004": 0,
    "MUS026": 0,
    "GEN004": 0,
    "MBD017": 0,
    "DIG021": 0,
    "PRG028": 0,
    "DIG007": 0,
    "NEO015": 0,
    "PRG029": 0,
    "BLD003": 0,
    "EXT003": 0,
    "SYM012": 0,
    "SKN001": 0,
    "INJ012": 0,
    "CIR031": 0,
    "MBD005": 0,
    "SYM013": 0,
    "DIG004": 0,
    "PRG013": 0,
    "INJ017": 0,
    "SYM011": 0,
    "MBD002": 0,
    "NVS015": 0,
    "END011": 0,
    "SYM017": 0,
    "EAR006": 0,
    "FAC030": 0,
    "FAC028": 0,
    "FAC027": 0,
    "END001": 0,
    "MUS011": 0,
    "INJ073": 0,
    "NEO039": 0,
    "RSP009": 0,
    "RSP008": 0,
    "GEN002": 0,
    "CIR012": 0,
    "INJ024": 0,
    "MUS002": 0,
    "PRG002": 0,
    "NEO073": 0,
    "DIG025": 0,
    "BLD007": 0,
    "RSP006": 0,
    "FAC023": 0,
    "GEN003": 0,
    "END007": 0,
    "CIR019": 0,
    "MUS013": 0,
    "SYM004": 0,
    "CIR011": 0,
    "NVS011": 0,
    "NVS016": 0,
    "MUS007": 0,
    "GEN009": 0,
    "SYM005": 0,
    "MBD012": 0,
    "INF002": 0,
    "INJ008": 0,
    "END009": 0,
    "FAC013": 0,
    "DIG013": 0,
    "MUS025": 0,
    "GEN006": 0,
    "MBD014": 0,
    "NVS009": 0,
    "CIR026": 0,
    "DIG012": 0,
    "FAC020": 0,
    "NEO022": 0,
    "EAR003": 0,
    "CIR009": 0,
    "INF006": 0,
    "DIG022": 0,
    "RSP001": 0,
    "DIG017": 0,
    "MBD018": 0,
    "SKN004": 0,
    "INJ037": 0,
    "NEO045": 0,
    "SYM002": 0,
    "FAC019": 0,
    "CIR013": 0,
    "SKN007": 0,
    "CIR039": 0,
    "EXT007": 0,
    "NVS006": 1,
    "RSP011": 0,
    "CIR016": 0,
    "MUS003": 0,
    "INF012": 0,
    "GEN005": 0,
    "NEO030": 1,
    "SYM008": 0,
    "INF003": 0,
    "MUS024": 0,
    "DIG010": 0,
    "CIR036": 0,
    "PRG008": 0,
    "MBD007": 0,
    "MUS009": 0,
    "SKN002": 0,
    "DIG015": 0,
    "INJ002": 0,
    "MBD024": 0,
    "NEO065": 0,
    "FAC010": 0,
    "MBD003": 0,
    "NEO033": 0,
    "GEN016": 0,
    "FAC026": 0,
    "EXT014": 0,
    "GEN021": 0,
    "MBD001": 0,
    "GEN008": 0,
    "CIR003": 0,
    "RSP007": 0,
    "INF004": 0,
    "INJ003": 0,
    "NVS020": 0,
    "EYE001": 0,
    "NEO051": 0,
    "NEO072": 0,
    "MBD021": 0,
    "BLD006": 0,
    "CIR035": 0,
    "CIR005": 0,
    "EAR001": 0,
    "GEN012": 0,
    "MBD025": 0,
    "GEN018": 0,
    "NVS019": 0,
    "NEO043": 0,
    "FAC012": 0,
    "MBD019": 0,
    "DIG020": 0,
    "NEO058": 0,
    "RSP016": 0,
    "NVS017": 0,
    "CIR033": 0,
    "MUS028": 0,
    "BLD008": 0,
    "NVS004": 0,
    "GEN007": 0,
    "INJ061": 0,
    "RSP003": 0,
    "SKN003": 0,
    "DIG011": 0,
    "EAR004": 0,
    "END016": 0,
    "FAC022": 0,
    "PRG001": 0,
    "CIR020": 0,
    "NEO070": 0,
    "MBD026": 0,
    "CIR029": 0,
    "INJ011": 0,
    "EXT012": 0,
    "GEN020": 0,
    "NEO068": 0,
    "INJ049": 0,
    "NEO035": 0,
    "patient_sex": "F",
    "finclass_group": "Medicare",
    "dschg_group": "Home"
}



# -------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------
st.title("Patient High Cost Risk Simulator")
st.sidebar.header("Patient Controls")

# -------------------------------------------------
# INITIALIZE SESSION STATE
# -------------------------------------------------
for k, v in raw_dict.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------
# RESET BUTTON
# -------------------------------------------------
if st.sidebar.button("Reset Patient Data"):
    for k, v in raw_dict.items():
        st.session_state[k] = v
    st.rerun()

# -------------------------------------------------
# VISITS
# -------------------------------------------------
st.sidebar.slider("Total Cost",0.0,5000000.0,step=1000.0,key="period_total_cost")

st.sidebar.slider("Inpatient Visits",0,50,key="ip_visits")
st.sidebar.slider("Outpatient Visits",0,200,key="op_visits")

# derived visits
st.session_state.num_visits = (
    st.session_state.ip_visits +
    st.session_state.op_visits
)

st.sidebar.slider(
    "Total Visits",
    0,
    250,
    value=st.session_state.num_visits,
    disabled=True
)

# -------------------------------------------------
# COSTS
# -------------------------------------------------
st.sidebar.slider(
    "Cost Last Period",
    0.0,
    1000000.0,
    step=1000.0,
    key="cost_lag1"
)

st.sidebar.slider(
    "Cost 2nd Last Period",
    0.0,
    1000000.0,
    step=1000.0,
    key="cost_lag2"
)

st.sidebar.slider(
    "Cost 3rd Last Period",
    0.0,
    1000000.0,
    step=1000.0,
    key="cost_lag3"
)

# derived cost history
st.session_state.cost_lag3_sum = (
    st.session_state.cost_lag1 +
    st.session_state.cost_lag2 +
    st.session_state.cost_lag3
)

st.sidebar.slider(
    "Cost History (3 Period Total)",
    0.0,
    3000000.0,
    value=st.session_state.cost_lag3_sum,
    disabled=True
)

# -------------------------------------------------
# OTHER FEATURES
# -------------------------------------------------
st.sidebar.slider("Length of Stay",0.0,365.0,key="los_sum")
st.sidebar.slider("Age",0,100,key="age_max")
st.sidebar.slider("Chronic Disease Burden",0,45,key="chronic_burden")

# diagnosis flags
st.sidebar.checkbox("Neurological Diagnosis (NVS015)",key="NVS015")
st.sidebar.checkbox("Endocrine Diagnosis (END009)",key="END009")
st.sidebar.checkbox("Fracture of facial bones (FAC008)",key="FAC008")
st.sidebar.checkbox("Facial Diagnosis (FAC014)",key="FAC014")

# categorical
st.sidebar.selectbox(
    "Financial Class",
    ["Medicare","Medicaid","Commercial","Self-Pay","Other"],
    key="finclass_group"
)

st.sidebar.selectbox(
    "Gender",
    ["M","F","U"],
    key="patient_sex"
)

# -------------------------------------------------
# BUILD MODEL INPUT
# -------------------------------------------------
model_dict = raw_dict.copy()

model_dict["ip_visits"] = st.session_state.ip_visits
model_dict["op_visits"] = st.session_state.op_visits
model_dict["num_visits"] = st.session_state.num_visits
model_dict["period_total_cost"] = st.session_state.period_total_cost
model_dict["cost_lag1"] = st.session_state.cost_lag1
model_dict["cost_lag2"] = st.session_state.cost_lag2
model_dict["cost_lag3"] = st.session_state.cost_lag3
model_dict["cost_lag3_sum"] = st.session_state.cost_lag3_sum



model_dict["los_sum"] = st.session_state.los_sum
model_dict["age_max"] = st.session_state.age_max

chronic = st.session_state.chronic_burden
model_dict["chronic_burden"] = chronic

# for i in range(1,6):
#     model_dict[f"chronic{i}"] = 1 if chronic >= i else 0

model_dict["NVS015"] = int(st.session_state.NVS015)
model_dict["END009"] = int(st.session_state.END009)
model_dict["FAC008"] = int(st.session_state.FAC008)
model_dict["FAC014"] = int(st.session_state.FAC014)

model_dict["patient_sex"] = st.session_state.patient_sex
model_dict["finclass_group"] = st.session_state.finclass_group
model_dict["dschg_group"] = "Home"

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
df = pd.DataFrame([model_dict])[feature_cols]

for c in cat_cols:
    df[c] = df[c].astype(str)

pool = Pool(df, cat_features=cat_idx)

prob = model.predict_proba(pool)[:,1][0]

# -------------------------------------------------
# DISPLAY
# -------------------------------------------------
st.progress(prob)

st.subheader("Predicted High Cost Risk")
st.metric("Risk Probability",f"{prob*100:.2f}%")

if prob > 0.5:
    st.error("High Cost Risk")
else:
    st.success("Low Cost Risk")


# st.dataframe(df)
st.subheader("Model Input Features")

search = st.text_input("Search Feature",value="",placeholder="Type to search features...")



table = df.T.reset_index()
table.columns = ["Feature", "Value"]

if search:
    table = table[table["Feature"].str.contains(search, case=False)]


st.dataframe(table, height=600, use_container_width=True)
