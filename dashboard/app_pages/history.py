"""Agent execution history: logged agent runs with their steps, timings and errors."""
import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

with st.container(horizontal=True, vertical_alignment="bottom"):
    limit = st.selectbox("Show the last", [20, 50, 100, 200], key="hist_limit", format_func=lambda n: f"{n} runs")
    only_patient = st.toggle("Only the selected patient", key="hist_only_patient",
                             disabled=not st.session_state.get("patient"))
    st.button("Refresh", icon=":material/refresh:", on_click=ui.refresh)
patient = st.session_state.get("patient") if only_patient else None
params = (("limit", limit),) + ((("patient_id", patient["patient_id"]),) if patient else ())
try:
    runs = ui.cached_get("/agent/history", params)
except ApiError as error:
    ui.show_error(error)
    st.stop()

if not runs:
    st.info("No agent runs logged yet. Ask a question on the Multi-agent assistant page.", icon=":material/info:")
    st.stop()

frame = pd.DataFrame(runs)
statuses = frame["status"].value_counts()
with st.container(horizontal=True):
    st.metric("Runs shown", len(frame), border=True)
    for status in ["ok", "partial", "fallback", "failed"]:
        st.metric(status.capitalize(), int(statuses.get(status, 0)), border=True)
    st.metric("Median time", f"{frame['duration_ms'].median():.0f} ms", border=True)

table = frame.assign(agents=frame["agents"].map(lambda a: ", ".join(a) or "—"),
                     errors=frame["errors"].map(len))
event = st.dataframe(
    table[["created_at", "status", "query", "agents", "errors", "duration_ms"]], hide_index=True,
    on_select="rerun", selection_mode="single-row", key="hist_table",
    column_config={"created_at": st.column_config.DatetimeColumn("When"), "status": "Status", "query": "Question",
                   "agents": "Agents", "errors": st.column_config.NumberColumn("Errors"),
                   "duration_ms": st.column_config.NumberColumn("ms", format="%.0f")},
    alt="Logged agent runs, newest first; select one to see its steps",
)
rows = event.selection.rows
run = runs[rows[0]] if rows else runs[0]
st.subheader("Run details" + ("" if rows else " (newest run; select a row for another)"), anchor=False)
st.markdown(f"**{run['query']}**  \nStatus `{run['status']}` · classifier `{run['classifier']}` · "
            f"intents {', '.join(run['intents']) or '—'} · run id `{run['run_id']}`")
if run["trace"]:
    st.plotly_chart(charts.trace_steps(run["trace"]), key="hist_trace",
                    alt=f"Time spent in each of the {len(run['trace'])} steps of this run")
    st.dataframe(pd.DataFrame(run["trace"]), hide_index=True, alt="Every step of the run with its status and detail")
for error in run["errors"]:
    st.warning(f"{error.get('agent')}: {error.get('message')}", icon=":material/warning:")
