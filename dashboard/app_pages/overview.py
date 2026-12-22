"""Executive overview: what is stored, class balance, model quality and recent agent activity."""
import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

try:
    with st.spinner("Loading the summary from the API..."):
        summary = ui.cached_get("/analytics/summary")
except ApiError as error:
    ui.show_error(error)
    st.stop()

datasets, counts = summary["datasets"], summary["counts"]


def patients(key: str) -> int:
    return datasets.get(key, {}).get("patients", 0)


st.subheader("Data", anchor=False)
with st.grid(5, gap="small"):
    st.metric("UCI patients", f"{patients('heart_disease'):,}", border=True, help="UCI Heart Disease, 4 hospitals")
    st.metric("PTB-XL patients", f"{patients('ptbxl'):,}", border=True, help="PTB-XL 12-lead ECG database")
    st.metric("App patients", f"{patients('app') + patients('app_synthetic'):,}", border=True,
              help=f"{patients('app_synthetic')} of them are synthetic test patients")
    st.metric("Clinical records", f"{counts['clinical_records']:,}", border=True)
    st.metric("ECG records", f"{counts['ecg_records']:,}", border=True)

st.subheader("Stored results", anchor=False)
with st.grid(5, gap="small"):
    st.metric("Risk predictions", f"{counts['risk_predictions']:,}", border=True, help="Model outputs (predicted)")
    st.metric("What-if runs", f"{counts['simulation_runs']:,}", border=True, help="Simulated scenarios")
    st.metric("Monitoring events", f"{counts['monitoring_events']:,}", border=True)
    st.metric("Agent runs", f"{counts['agent_runs']:,}", border=True)
    st.metric("ECG uploads", f"{counts['ecg_uploads']:,}", border=True)

synthetic = [v["name"] for v in datasets.values() if v.get("is_synthetic") and v["patients"]]
if synthetic:
    st.caption("Synthetic (not real people): " + ", ".join(synthetic))

balance = summary["class_balance"]
left, right = st.columns(2)
with left.card("UCI diagnosis by site", icon=":material/monitor_heart:",
               caption=f"{balance['heart_disease']['with_disease']:,} with disease, "
                       f"{balance['heart_disease']['without_disease']:,} without (measured)"):
    if balance["heart_disease"]["by_site"]:
        st.plotly_chart(charts.class_balance_uci(balance["heart_disease"]["by_site"]),
                        alt="UCI records per hospital, split into with and without heart disease")
    else:
        st.caption("No UCI records loaded.")
with right.card("PTB-XL diagnostic classes", icon=":material/ecg:",
                caption=f"{balance['ptbxl']['records_without_superclass']:,} records have no superclass"):
    if balance["ptbxl"]["superclasses"]:
        st.plotly_chart(charts.class_balance_ptbxl(balance["ptbxl"]["superclasses"]),
                        alt="Number of PTB-XL ECG records per diagnostic superclass, NORM most common")
    else:
        st.caption("No PTB-XL records loaded.")

st.subheader("Models", anchor=False)
models = summary["models"]
left, right = st.columns(2)
with left.card("Cardiac risk model", icon=":material/model_training:",
               caption=models.get("cardiac_risk", {}).get("model", "not trained")):
    test = models.get("cardiac_risk", {}).get("test") or {}
    if test:
        with st.container(horizontal=True):
            st.metric("ROC-AUC", f"{test['roc_auc']:.3f}", border=True,
                      help=f"95% CI {test['roc_auc_95ci'][0]}–{test['roc_auc_95ci'][1]} on {test['records']} test records")
            st.metric("Recall", f"{test['recall']:.3f}", border=True)
            st.metric("Precision", f"{test['precision']:.3f}", border=True)
    else:
        st.caption("No model card found.")
with right.card("ECG model", icon=":material/ecg:", caption=models.get("ecg", {}).get("model", "not trained")):
    test = models.get("ecg", {}).get("test") or {}
    if test:
        with st.container(horizontal=True):
            st.metric("Macro ROC-AUC", f"{test['macro_auc']:.3f}", border=True,
                      help=f"95% CI {test['macro_auc_95ci'][0]}–{test['macro_auc_95ci'][1]} on {test['records']} test ECGs")
            st.metric("Macro F1", f"{test['macro_f1']:.3f}", border=True)
            st.metric("Test ECGs", f"{test['records']:,}", border=True)
    else:
        st.caption("No model card found.")
st.page_link("app_pages/models.py", label="Model details", icon=":material/insights:")

with st.card("Recent agent runs", icon=":material/history:"):
    recent = summary["recent_agent_runs"]
    if recent:
        frame = pd.DataFrame(recent)
        frame["agents"] = frame["agents"].map(lambda names: ", ".join(names) or "—")
        st.dataframe(frame[["created_at", "status", "query", "agents"]], hide_index=True,
                     column_config={"created_at": st.column_config.DatetimeColumn("When"),
                                    "status": "Status", "query": "Question", "agents": "Agents"},
                     alt="The five most recent questions asked to the agents and their status")
    else:
        st.caption("No agent runs yet. Ask a question on the Multi-agent assistant page.")
