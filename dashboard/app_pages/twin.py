"""Digital twin simulation: the patient's twin with value sources, what-if scenarios and a sensitivity curve."""
import json
from collections import Counter

import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

client = ui.get_client()
WHAT_IF = {  # parameter: (label, minimum, maximum, step)
    "systolic_bp": ("Systolic BP (mmHg)", 50.0, 260.0, 1.0),
    "cholesterol": ("Cholesterol (mg/dL)", 50.0, 700.0, 5.0),
    "max_heart_rate": ("Max heart rate in exercise test (bpm)", 40.0, 250.0, 1.0),
    "st_depression": ("ST depression (mm)", -5.0, 10.0, 0.1),
    "age": ("Age (years)", 18.0, 120.0, 1.0),
}
YES_NO = {"exercise_angina": "Exercise angina", "fasting_blood_sugar_high": "Fasting blood sugar > 120 mg/dL"}

patient = ui.current_patient()
pid, dataset = patient["patient_id"], patient["dataset"]
with_ecg = dataset in ui.ECG_DATASETS and st.toggle("Include ECG model outputs (slower)", key="twin_ecg")
try:
    with st.spinner("Building the twin..."):
        twin = ui.cached_get(f"/patients/{pid}/twin", (("dataset", dataset), ("ecg", with_ecg)))
except ApiError as error:
    ui.show_error(error)
    st.stop()

parameters = twin["parameters"]
sources = Counter(p["source"] for p in parameters.values())
st.subheader(f"Twin of patient {pid}", anchor=False)
st.caption(f"{twin['dataset_name']} · latest record {twin['latest_record']} · built {twin['built_at'][:19]} UTC")
with st.container(horizontal=True):
    for source in ["measured", "predicted", "imputed", "unavailable"]:
        st.metric(source.capitalize(), sources.get(source, 0), border=True, help=f"Parameters whose value is {source}")
ui.source_legend()
show = st.segmented_control("Show", ["Known values", "All parameters"], default="Known values", required=True,
                            key="twin_show")
table = ui.parameter_table(parameters)
if show == "Known values":
    table = table[table["Source"] != "unavailable"]
st.dataframe(table, hide_index=True, alt="Every twin parameter with its value, unit and source")

st.subheader("What if?", anchor=False)
if dataset not in ui.RISK_DATASETS:
    ui.not_applicable("What-if scenarios re-run the cardiac risk model, which needs chest pain type and exercise "
                      "test values that PTB-XL does not record.")
    st.stop()


def current(name: str):
    p = parameters.get(name, {})
    return None if p.get("source") == "unavailable" else p.get("value")


st.caption("Change one or more values. The risk model runs again on the changed values; the result is a "
           "simulated estimate, not a prediction of what would happen to this person.")
with st.form("twin_whatif"):
    columns = st.columns(3)
    new_values = {}
    for i, (name, (label, low, high, step)) in enumerate(WHAT_IF.items()):
        now = current(name)
        new_values[name] = columns[i % 3].number_input(
            label, min_value=low, max_value=high, step=step, value=None if now is None else float(now),
            help=f"Now: {now if now is not None else 'not recorded'} ({parameters.get(name, {}).get('source', '')})")
    for i, (name, label) in enumerate(YES_NO.items(), start=len(WHAT_IF)):
        now = current(name)
        options = ["no change", "yes", "no"]
        new_values[name] = columns[i % 3].selectbox(label, options, help=f"Now: {now}")
    save = st.toggle("Save this run in the database", value=False)
    submitted = st.form_submit_button("Run what-if", icon=":material/science:", type="primary")

if submitted:
    changes = {}
    for name, value in new_values.items():
        if name in YES_NO:
            if value != "no change" and (value == "yes") != current(name):
                changes[name] = value == "yes"
        elif value is not None and value != current(name):
            changes[name] = value
    if not changes:
        st.info("No value was changed.", icon=":material/info:")
    else:
        try:
            with st.spinner("Re-running the risk model..."):
                run = client.post(f"/patients/{pid}/simulations", {"changes": changes, "save": save},
                                  params={"dataset": dataset})
        except ApiError as error:
            ui.show_error(error)
        else:
            if save:
                ui.refresh()
            result = run["result"]
            base = result["baseline_risk"]["probability"] if result["baseline_risk"] else None
            scen = result["scenario_risk"]["probability"] if result["scenario_risk"] else None
            left, right = st.columns([2, 3])
            with left:
                st.plotly_chart(charts.baseline_vs_scenario(base, scen),
                                alt=f"Risk {base:.0%} now (predicted) and {scen:.0%} in the what-if (simulated)"
                                if base is not None and scen is not None else "Risk not available")
                if result["risk_difference"] is not None:
                    st.metric("Change in predicted risk", f"{result['risk_difference']:+.1%}",
                              delta=f"{result['risk_difference']:+.1%}", delta_color="inverse", border=True,
                              delta_description="what-if minus baseline")
                if run["run_id"]:
                    st.caption(f"Saved as simulation run {run['run_id']}.")
            with right:
                st.markdown("**Changes**")
                st.dataframe(pd.DataFrame(result["changes"]).astype({"before": str, "after": str}), hide_index=True,
                             alt="Each changed value before and after, and whether the risk model uses it")
                if result["not_used_by_risk_model"]:
                    st.caption("Not used by the risk model, so they cannot change the result: "
                               + ", ".join(result["not_used_by_risk_model"]))
                with st.expander("Assumptions"):
                    for line in result["assumptions"]:
                        st.markdown(f"- {line}")
            if result.get("risk_unavailable_reason"):
                st.warning(result["risk_unavailable_reason"], icon=":material/warning:")
            st.caption(result["disclaimer"])

st.subheader("Sensitivity", anchor=False)
st.caption("Predicted risk while one value moves across a range and everything else stays as it is now (simulated).")
with st.container(horizontal=True, vertical_alignment="bottom"):
    parameter = st.selectbox("Value", list(WHAT_IF)[:4], format_func=lambda n: WHAT_IF[n][0], key="twin_sens_param")
    label, low, high, step = WHAT_IF[parameter]
    defaults = {"systolic_bp": (100.0, 180.0, 5.0), "cholesterol": (150.0, 350.0, 10.0),
                "max_heart_rate": (100.0, 190.0, 5.0), "st_depression": (0.0, 4.0, 0.25)}[parameter]
    start = st.number_input("From", min_value=low, max_value=high, value=defaults[0], key=f"twin_from_{parameter}")
    stop = st.number_input("To", min_value=low, max_value=high, value=defaults[1], key=f"twin_to_{parameter}")
    step_size = st.number_input("Step", min_value=step, max_value=high - low, value=defaults[2],
                                key=f"twin_step_{parameter}")
try:
    sweep = ui.cached_post(f"/patients/{pid}/sensitivity",
                           json.dumps({"parameter": parameter, "start": start, "stop": stop, "step": step_size}),
                           (("dataset", dataset),))
except ApiError as error:
    ui.show_error(error)
else:
    st.plotly_chart(charts.sensitivity_curve(sweep["points"], label, current(parameter)),
                    alt=f"Simulated risk as {label} goes from {start:g} to {stop:g}")

try:
    runs = ui.cached_get(f"/patients/{pid}/simulations", (("dataset", dataset),))
except ApiError as error:
    ui.show_error(error)
    runs = []
if runs:
    with st.expander(f"Saved what-if runs ({len(runs)})"):
        frame = pd.DataFrame(runs)
        frame["changes"] = frame["changes"].map(
            lambda items: ", ".join(f"{c['parameter']} {c['before']}→{c['after']}" for c in items))
        st.dataframe(frame, hide_index=True, alt="What-if runs saved for this patient, newest first")
