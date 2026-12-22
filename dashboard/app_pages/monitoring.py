"""Health monitoring: run the rule checks on the stored measurements and see the events over time."""
import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

client = ui.get_client()
VITALS = ["heart_rate", "systolic_bp", "diastolic_bp", "spo2", "cholesterol", "weight"]
UNITS = {"heart_rate": "bpm", "systolic_bp": "mmHg", "diastolic_bp": "mmHg", "spo2": "%", "cholesterol": "mg/dL",
         "weight": "kg"}
SEVERITY_TEXT = {"critical": ":red-badge[:material/error: critical]",
                 "warning": ":orange-badge[:material/warning: warning]", "info": ":gray-badge[:material/info: info]"}

patient = ui.current_patient()
pid, dataset = patient["patient_id"], patient["dataset"]
st.caption("Thresholds come from agents/monitoring_agent/thresholds.yaml (educational, with cited sources). "
           "They are not clinical alarm limits.")

st.subheader(f"Current check for patient {pid}", anchor=False)
try:
    with st.spinner("Running the monitoring rules..."):
        check = ui.cached_post(f"/patients/{pid}/monitoring", None, (("dataset", dataset), ("save", False)))
except ApiError as error:
    ui.show_error(error)
    st.stop()

counts = check["counts"]
with st.container(horizontal=True):
    st.metric("Critical", counts.get("critical", 0), border=True, help="Needs attention by the rules' standard")
    st.metric("Warning", counts.get("warning", 0), border=True)
    st.metric("Info", counts.get("info", 0), border=True, help="Notes such as missing or undated values")
st.markdown(check["summary"])
st.caption(f"Rules: {check['rules']} · not saved yet")
events = check["events"]
if events:
    frame = pd.DataFrame(events)
    frame["severity"] = pd.Categorical(frame["severity"], ["critical", "warning", "info"], ordered=True)
    frame = frame.sort_values("severity")
    frame["value"] = frame["value"].map(lambda v: "" if v is None else str(v))  # numbers, yes/no and text
    st.dataframe(frame[["severity", "event_type", "parameter", "value", "threshold", "message", "source",
                        "measured_at"]], hide_index=True,
                 column_config={"measured_at": st.column_config.DatetimeColumn("Measured at")},
                 alt="Monitoring findings for this patient, most severe first")
if st.button("Save these events", icon=":material/save:",
             help="Runs the check again and stores its events in health_monitoring_events"):
    try:
        client.post(f"/patients/{pid}/monitoring", params={"dataset": dataset, "save": True})
    except ApiError as error:
        ui.show_error(error)
    else:
        ui.refresh()
        ui.flash("Monitoring events saved.")
        st.rerun()

st.subheader("Saved events over time", anchor=False)
try:
    stored = ui.cached_get(f"/patients/{pid}/monitoring/events", (("dataset", dataset), ("limit", 500)))
except ApiError as error:
    ui.show_error(error)
    stored = []
if not stored:
    st.caption("No events saved for this patient yet.")
else:
    st.markdown(" · ".join(f"{SEVERITY_TEXT[s]} {sum(e['severity'] == s for e in stored)}"
                           for s in ["critical", "warning", "info"]))
    st.plotly_chart(charts.events_timeline(stored),
                    alt=f"{len(stored)} saved monitoring events for this patient by time and parameter; "
                        "the marker shape shows the severity")

st.subheader("Vital signs", anchor=False)
try:
    history = ui.cached_get(f"/patients/{pid}/measurements", (("dataset", dataset),))
except ApiError as error:
    ui.show_error(error)
    history = []
figure = charts.history_lines(history, VITALS, UNITS) if history else None
if figure is not None and figure.data:
    st.plotly_chart(figure, alt="Measured vital signs of this patient over time")
elif dataset in ui.ECG_DATASETS:
    st.caption("PTB-XL stores no vital signs; the heart rate comes from each ECG on the ECG analysis page.")
else:
    st.caption("No vital signs stored for this patient.")
