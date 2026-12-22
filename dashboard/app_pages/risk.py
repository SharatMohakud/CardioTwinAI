"""Cardiac risk analysis: predicted risk from the latest stored measurements, or from values typed in."""
import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

client = ui.get_client()
RISK_INPUTS = ["age", "sex", "chest_pain_type", "systolic_bp", "cholesterol", "max_heart_rate", "st_depression",
               "fasting_blood_sugar_high", "resting_ecg", "exercise_angina"]
CHEST_PAIN = {1: "1 typical angina", 2: "2 atypical angina", 3: "3 non-anginal pain", 4: "4 no chest pain"}
RESTING_ECG = {0: "0 normal", 1: "1 ST-T abnormality", 2: "2 left ventricular hypertrophy"}
YES_NO = {None: "not known", True: "yes", False: "no"}

st.info(ui.UCI_CAVEAT, icon=":material/groups:")
patient = ui.current_patient()
pid, dataset = patient["patient_id"], patient["dataset"]

try:
    threshold = ui.cached_get("/analytics/models")["cardiac_risk"]["card"]["threshold"]
except (ApiError, KeyError, TypeError):
    threshold = 0.5


def show_result(result: dict) -> None:
    gauge, factors = st.columns([2, 3])
    with gauge:
        st.plotly_chart(charts.risk_gauge(result["probability"], threshold),
                        alt=f"Predicted risk {result['probability']:.0%}, threshold {threshold:.0%}")
        st.markdown(f"Label: **{result['predicted_label'].replace('_', ' ')}** "
                    f"{ui.source_label('predicted')}  \nModel: {result['model_name']} {result['model_version']}")
    with factors:
        st.markdown("**Top factors** (how each input moved this prediction)")
        st.plotly_chart(charts.factor_bars(result["top_features"]),
                        alt="Inputs that raised or lowered this predicted risk the most")
    if result.get("imputed_features"):
        st.caption("Not measured, filled in with a typical training value (imputed): "
                   + ", ".join(result["imputed_features"]))
    st.caption(result.get("disclaimer", ""))


st.subheader(f"Patient {pid}", anchor=False)
if dataset not in ui.RISK_DATASETS:
    ui.not_applicable("PTB-XL records have no chest pain type or exercise test values, which the risk model needs. "
                      "Use ECG analysis for this patient, or try the model with your own values below.")
else:
    try:
        with st.spinner("Predicting risk..."):
            stored = ui.cached_get(f"/patients/{pid}/risk", (("dataset", dataset), ("save", False)))
            twin = ui.cached_get(f"/patients/{pid}/twin", (("dataset", dataset),))
    except ApiError as error:
        ui.show_error(error)
    else:
        show_result(stored["risk"])
        with st.expander("Model inputs and where they come from", expanded=True):
            ui.source_legend()
            st.dataframe(ui.parameter_table(twin["parameters"], RISK_INPUTS), hide_index=True,
                         alt="Each risk model input with its value and whether it was measured or imputed")
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("Save this prediction", icon=":material/save:",
                         help="Stores the twin and this prediction in the database (cardiac_risk_predictions)"):
                try:
                    saved = client.get(f"/patients/{pid}/risk", dataset=dataset, save=True)
                except ApiError as error:
                    ui.show_error(error)
                else:
                    ui.refresh()
                    st.success(f"Saved as twin state {saved['saved_state_id']}.", icon=":material/check_circle:")
        try:
            stored_rows = ui.cached_get(f"/patients/{pid}/predictions", (("dataset", dataset),))
        except ApiError as error:
            ui.show_error(error)
            stored_rows = []
        if stored_rows:
            with st.expander(f"Saved predictions ({len(stored_rows)})"):
                st.dataframe(pd.DataFrame(stored_rows)[["created_at", "source", "probability", "predicted_label",
                                                        "model_name", "model_version", "simulation_run_id"]],
                             hide_index=True, alt="Risk predictions saved for this patient, newest first")

st.subheader("Try the model with your own values", anchor=False)
st.caption("Nothing is stored. Leave a value empty if it is not known; the model then fills in a typical value.")
with st.form("risk_manual"):
    row1 = st.columns(4)
    age = row1[0].number_input("Age (years)", min_value=18, max_value=120, value=55)
    sex = row1[1].segmented_control("Sex", ["female", "male"], default="male", required=True)
    chest = row1[2].selectbox("Chest pain type", list(CHEST_PAIN), index=3, format_func=CHEST_PAIN.get)
    resting_ecg = row1[3].selectbox("Resting ECG", [None, *RESTING_ECG],
                                    format_func=lambda v: "not known" if v is None else RESTING_ECG[v])
    row2 = st.columns(4)
    bp = row2[0].number_input("Resting systolic BP (mmHg)", min_value=50, max_value=260, value=None)
    chol = row2[1].number_input("Cholesterol (mg/dL)", min_value=50, max_value=700, value=None)
    max_hr = row2[2].number_input("Max heart rate in exercise test", min_value=40, max_value=250, value=None)
    st_dep = row2[3].number_input("ST depression (mm)", min_value=-5.0, max_value=10.0, value=None, step=0.1)
    row3 = st.columns(4)
    angina = row3[0].selectbox("Exercise angina", list(YES_NO), format_func=YES_NO.get)
    fbs = row3[1].selectbox("Fasting blood sugar > 120 mg/dL", list(YES_NO), format_func=YES_NO.get)
    submitted = st.form_submit_button("Predict", icon=":material/play_arrow:", type="primary")
if submitted:
    features = {"age": age, "sex": sex, "chest_pain_type": chest, "resting_bp": bp, "cholesterol": chol,
                "max_heart_rate": max_hr, "st_depression": st_dep, "fasting_blood_sugar_high": fbs,
                "resting_ecg": resting_ecg, "exercise_angina": angina}
    try:
        with st.spinner("Predicting..."):
            manual = client.post("/risk/predict", {k: v for k, v in features.items() if v is not None})
    except ApiError as error:
        ui.show_error(error)
    else:
        show_result(manual)
