"""Multi-agent assistant: ask a question, see the combined answer and every step the agents took."""
import uuid

import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.api_client import ApiError

client = ui.get_client()
AGENT_TITLES = {"risk_agent": "Cardiac risk", "ecg_agent": "ECG", "digital_twin_agent": "What-if",
                "monitoring_agent": "Monitoring"}
SUGGESTIONS = {
    ":material/monitor_heart: Risk": "Analyze the cardiac risk of this patient",
    ":material/ecg: ECG": "Analyze this patient's ECG",
    ":material/science: What-if": "What happens if the systolic blood pressure changes to 130?",
    ":material/notifications_active: Trends": "Show the health trends for this patient",
}

if "chat" not in st.session_state:
    st.session_state.chat = []
patient = st.session_state.get("patient")
use_patient = st.toggle(f"Ask about the selected patient ({patient['patient_id']})" if patient
                        else "Ask about the selected patient", value=bool(patient), disabled=not patient,
                        key="chat_use_patient",
                        help="Questions can also name a patient, e.g. 'risk of cleveland-0001'.")
st.caption("Rule-based routing (no language model): keywords pick the agents, templates write the answer.")


def show_response(response: dict) -> None:
    trace = response.get("trace", [])
    label = f"{len(trace)} steps · {response.get('duration_ms', 0):.0f} ms · {response.get('status', '')}"
    with st.status(label, type="compact", state="error" if response.get("status") == "failed" else "complete"):
        for step in trace:
            state = "error" if step.get("status") not in ("ok", None) else "complete"
            with st.status(f"{step['step']} · {step.get('ms', 0):.0f} ms", type="step", state=state):
                st.caption(step.get("detail") or step.get("status", ""))
    patient_line = response.get("patient_id")
    if patient_line:
        st.caption(f"Patient {patient_line}")
    for section in response.get("sections", []):
        title = AGENT_TITLES.get(section["agent"], section["agent"])
        st.markdown(f"**{title}** · {section['summary']}")
        items = [i for i in section.get("items", []) if i["source"] != "unavailable" and i["value"] is not None]
        if section["status"] == "ok" and items:
            st.dataframe(pd.DataFrame([{"Value": i["label"], "Result": f"{i['value']} {i.get('unit') or ''}".strip(),
                                        "Source": ui.SOURCE_TEXT.get(i["source"], i["source"]),
                                        "From": i.get("origin") or ""} for i in items]),
                         hide_index=True, alt=f"{title} results with the source of each value")
    for error in response.get("errors", []):
        st.warning(f"{error['agent']}: {error['message']}", icon=":material/warning:")
    for note in response.get("notes", []):
        st.caption(note)
    if response.get("disclaimer"):
        st.caption(response["disclaimer"])


for message in st.session_state.chat:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        elif message.get("error"):
            st.error(message["content"], icon=":material/error:")
        else:
            show_response(message["response"])

prompt = st.chat_input("Ask about a patient's risk, ECG, a what-if or trends")
if not st.session_state.chat:
    picked = st.pills("Try asking", list(SUGGESTIONS), key="chat_suggestion", label_visibility="collapsed")
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]

if prompt:
    st.session_state.chat.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        body = {"query": prompt}
        if use_patient and patient:
            body.update(patient_id=patient["patient_id"], dataset=patient["dataset"])
        try:
            with st.spinner("The agents are working..."):
                response = client.post("/agent/query", body)
        except ApiError as error:
            ui.show_error(error)
            st.session_state.chat.append({"id": uuid.uuid4().hex, "role": "assistant", "error": True,
                                          "content": f"{error.title}: {error.message}"})
        else:
            show_response(response)
            st.session_state.chat.append({"id": uuid.uuid4().hex, "role": "assistant", "response": response})
            ui.refresh()

if st.session_state.chat:
    st.button("Clear conversation", icon=":material/delete:", type="tertiary",
              on_click=lambda: st.session_state.update(chat=[], chat_suggestion=None))
