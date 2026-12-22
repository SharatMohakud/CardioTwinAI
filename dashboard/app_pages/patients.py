"""Patient management: browse patients, see measurement history, add app patients and measurements."""
from datetime import UTC, datetime, time

import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

client = ui.get_client()
APP_DATASETS = {"app", "app_synthetic"}
HISTORY_PARAMETERS = ["systolic_bp", "diastolic_bp", "heart_rate", "cholesterol", "spo2", "max_heart_rate",
                      "st_depression", "weight", "age"]
UNITS = {"systolic_bp": "mmHg", "diastolic_bp": "mmHg", "heart_rate": "bpm", "cholesterol": "mg/dL", "spo2": "%",
         "max_heart_rate": "bpm", "st_depression": "mm", "weight": "kg", "age": "years", "height": "cm"}

# --- browse ---------------------------------------------------------------------------------------
st.subheader("All patients", anchor=False)
with st.container(horizontal=True, vertical_alignment="bottom"):
    dataset_name = st.selectbox("Dataset", ["All datasets", *ui.DATASETS], key="pm_dataset")
    sex = st.segmented_control("Sex", ["female", "male"], key="pm_sex")
    search = st.text_input("Patient id starts with", key="pm_search", max_chars=40)
    size = st.selectbox("Rows", [25, 50, 100], index=1, key="pm_size")
page_number = st.session_state.get("pm_page", 1)
params = (("dataset", ui.DATASETS.get(dataset_name)), ("sex", sex), ("search", search.strip() or None),
          ("limit", size), ("offset", (page_number - 1) * size))
try:
    listing = ui.cached_get("/patients", params)
except ApiError as error:
    ui.show_error(error)
    st.stop()

pages = max(1, -(-listing["total"] // size))
if page_number > pages:
    st.session_state.pm_page = page_number = 1
frame = pd.DataFrame(listing["items"])
if frame.empty:
    st.info("No patient matches these filters.", icon=":material/person_search:")
else:
    frame["synthetic"] = frame["is_synthetic"].map({True: "yes", False: "no"})
    event = st.dataframe(
        frame[["patient_id", "dataset_name", "source", "sex", "records", "synthetic"]], hide_index=True,
        on_select="rerun", selection_mode="single-row", key="pm_table",
        column_config={"patient_id": "Patient id", "dataset_name": "Dataset", "source": "Source",
                       "sex": "Sex", "records": st.column_config.NumberColumn("Records"),
                       "synthetic": "Synthetic"},
        alt="Patients matching the filters, one row per patient",
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        st.number_input("Page", min_value=1, max_value=pages, key="pm_page", width=120)
        st.caption(f"{listing['total']:,} patients · page {page_number} of {pages}")
        rows = event.selection.rows
        if rows:
            picked = listing["items"][rows[0]]
            st.button(f"Open {picked['patient_id']}", icon=":material/person:", on_click=ui.select_patient,
                      args=(picked["patient_id"], picked["dataset"]),
                      help="Make this the selected patient in the sidebar, for every page")

# --- selected patient -----------------------------------------------------------------------------
patient = st.session_state.get("patient")
if patient:
    st.subheader(f"Patient {patient['patient_id']}", anchor=False)
    st.caption(f"{patient['dataset_name']} · {patient['sex']} · {patient['records']} stored record(s)"
               + (" · synthetic test patient" if patient["is_synthetic"] else ""))
    try:
        history = ui.cached_get(f"/patients/{patient['patient_id']}/measurements",
                                (("dataset", patient["dataset"]),))
    except ApiError as error:
        ui.show_error(error)
        history = []
    if not history:
        st.info("No measurements stored for this patient yet.", icon=":material/info:")
    else:
        if not any(entry.get("recorded_at") for entry in history):
            st.caption("This dataset has no dates, so records are shown in stored order.")
        figure = charts.history_lines(history, HISTORY_PARAMETERS, UNITS)
        if figure.data:
            with st.card("Measurement history", icon=":material/show_chart:", caption="All values measured (solid)"):
                st.plotly_chart(figure, alt=f"Measured values over time for patient {patient['patient_id']}")
        values = pd.DataFrame([{"record": e["record_id"], "recorded at": e.get("recorded_at"), **e["values"]}
                               for e in history])
        with st.expander(f"All stored values ({len(history)} records)"):
            st.dataframe(values, hide_index=True, alt="Every stored measurement record of this patient")

# --- add data -------------------------------------------------------------------------------------
st.subheader("Add data", anchor=False)
st.caption("Only app patients can be changed. UCI and PTB-XL records are read-only.")
left, right = st.columns(2)

with left.card("New app patient", icon=":material/person_add:"):
    with st.form("pm_new_patient", border=False):
        new_sex = st.segmented_control("Sex", ["female", "male"], default="female", required=True)
        synthetic = st.toggle("Synthetic test patient", value=True,
                              help="Turn off only for a real person whose data you may store here.")
        new_id = st.text_input("Patient id (optional)", max_chars=40, placeholder="generated if empty")
        if st.form_submit_button("Create patient", icon=":material/person_add:", type="primary"):
            body = {"sex": new_sex, "is_synthetic": synthetic}
            if new_id.strip():
                body["patient_id"] = new_id.strip()
            try:
                created = client.post("/patients", body)
            except ApiError as error:
                ui.show_error(error)
            else:
                ui.refresh()
                ui.select_patient(created["patient_id"], created["dataset"])
                ui.flash(f"Created {created['patient_id']} ({created['dataset_name']}). It is now selected.")
                st.rerun()

with right.card("New measurement", icon=":material/add_chart:",
                caption=f"For {patient['patient_id']}" if patient else None):
    if not patient:
        st.caption("Choose a patient in the sidebar.")
    elif patient["dataset"] not in APP_DATASETS:
        st.caption(f"{patient['dataset_name']} records are read-only. Select or create an app patient.")
    else:
        with st.form("pm_new_measurement", border=False):
            day_col, time_col = st.columns(2)
            today = datetime.now(UTC).date()
            day = day_col.date_input("Measured on", value=today, max_value=today)
            at = time_col.time_input("At (UTC)", value=time(9, 0))
            vitals = st.columns(3)
            systolic = vitals[0].number_input("Systolic BP (mmHg)", min_value=50, max_value=260, value=None)
            diastolic = vitals[1].number_input("Diastolic BP (mmHg)", min_value=30, max_value=150, value=None)
            heart_rate = vitals[2].number_input("Resting heart rate (bpm)", min_value=20, max_value=250, value=None)
            more = st.columns(3)
            spo2 = more[0].number_input("SpO2 (%)", min_value=50, max_value=100, value=None)
            cholesterol = more[1].number_input("Cholesterol (mg/dL)", min_value=50, max_value=700, value=None)
            weight = more[2].number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=None, step=0.5)
            with st.expander("Risk-model inputs (exercise test and history)"):
                risk = st.columns(3)
                age = risk[0].number_input("Age (years)", min_value=18, max_value=120, value=None)
                chest_pain = risk[1].selectbox("Chest pain type", [None, 1, 2, 3, 4],
                                               format_func=lambda v: "not given" if v is None else
                                               {1: "1 typical angina", 2: "2 atypical", 3: "3 non-anginal",
                                                4: "4 none"}[v])
                max_hr = risk[2].number_input("Max heart rate in exercise test", min_value=40, max_value=250,
                                              value=None)
                risk2 = st.columns(3)
                st_dep = risk2[0].number_input("ST depression (mm)", min_value=-5.0, max_value=10.0, value=None,
                                               step=0.1)
                angina = risk2[1].selectbox("Exercise angina", [None, True, False],
                                            format_func=lambda v: {None: "not given", True: "yes", False: "no"}[v])
                fbs = risk2[2].selectbox("Fasting blood sugar > 120 mg/dL", [None, True, False],
                                         format_func=lambda v: {None: "not given", True: "yes", False: "no"}[v])
            note = st.text_input("Note (optional)", max_chars=500)
            if st.form_submit_button("Save measurement", icon=":material/save:", type="primary"):
                values = {"systolic_bp": systolic, "diastolic_bp": diastolic, "heart_rate": heart_rate,
                          "spo2": spo2, "cholesterol": cholesterol, "weight": weight, "age": age,
                          "chest_pain_type": chest_pain, "max_heart_rate": max_hr, "st_depression": st_dep,
                          "exercise_angina": angina, "fasting_blood_sugar_high": fbs}
                body = {k: v for k, v in values.items() if v is not None}
                body["measured_at"] = datetime.combine(day, at, tzinfo=UTC).isoformat()
                if note.strip():
                    body["note"] = note.strip()
                try:
                    client.post(f"/patients/{patient['patient_id']}/measurements", body)
                except ApiError as error:
                    ui.show_error(error)
                else:
                    ui.refresh()
                    ui.flash("Measurement saved (source: measured).")
                    st.rerun()
