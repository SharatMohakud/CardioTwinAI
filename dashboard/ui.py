"""Shared Streamlit helpers: the API client, cached reads, the patient selector, labels and errors.

The dashboard reads and writes only through the REST API (dashboard.api_client). It never imports
the database, model or agent code.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config.settings import get_settings
from dashboard.api_client import ApiClient, ApiError

DISCLAIMER = (
    "Research and educational prototype, not a medical device. Predictions are model outputs and "
    "what-if results are model-based estimates, not diagnoses or treatment advice."
)
UCI_CAVEAT = (
    "The risk model was trained on UCI Heart Disease (1988): patients referred for angiography at four "
    "hospitals. Its probabilities describe that referral population, not the general public."
)
DATASETS = {
    "UCI Heart Disease": "heart_disease",
    "PTB-XL ECG": "ptbxl",
    "App patients": "app",
    "App test patients": "app_synthetic",
}
RISK_DATASETS = {"heart_disease", "app", "app_synthetic"}
ECG_DATASETS = {"ptbxl"}
SOURCE_LABELS = {
    "measured": ":blue-badge[:material/straighten: measured]",
    "predicted": ":violet-badge[:material/model_training: predicted]",
    "simulated": ":orange-badge[:material/science: simulated]",
    "imputed": ":gray-badge[:material/edit_note: imputed]",
    "unavailable": ":gray-badge[:material/block: unavailable]",
}
SOURCE_TEXT = {
    "measured": "measured (solid)",
    "predicted": "predicted (outlined)",
    "simulated": "simulated (dashed)",
    "imputed": "imputed (hatched)",
    "unavailable": "unavailable",
}


def _new_client() -> ApiClient:
    settings = get_settings()
    return ApiClient(settings.api_url, settings.api_key, timeout=settings.api_timeout_s)


@st.cache_resource
def get_client() -> ApiClient:
    return _new_client()


@st.cache_data(ttl=60, show_spinner=False)
def cached_get(path: str, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    """GET with a one-minute cache, for reads that many reruns repeat. Errors are not cached."""
    return get_client().get(path, **dict(params))


@st.cache_data(ttl=300, show_spinner=False)
def cached_post(path: str, body_json: str | None = None, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    """For POSTs that only compute and store nothing (ECG analysis, sensitivity, unsaved checks)."""
    import json

    return get_client().post(path, json.loads(body_json) if body_json else None, params=dict(params) or None)


@st.cache_data(ttl=600, show_spinner=False)
def cached_bytes(path: str) -> bytes:
    return get_client().get_bytes(path)


def refresh() -> None:
    """Forget cached reads after a write, so every page shows the new data."""
    cached_get.clear()
    cached_post.clear()


def show_error(error: ApiError) -> None:
    st.error(error.message, title=error.title, icon=":material/error:")
    for detail in error.details:
        st.caption(f"{detail.get('location', '')}: {detail.get('message', '')}")
    if error.request_id:
        st.caption(f"Request id: `{error.request_id}` (search the API log for it)")


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


def source_legend() -> None:
    st.caption(
        "Where each value comes from: " + " · ".join(SOURCE_LABELS.values())
        + ". In charts: measured is solid, predicted outlined, simulated dashed, imputed hatched."
    )


def patient_selector() -> dict[str, Any] | None:
    """Sidebar: pick a dataset and a patient. The choice is kept in st.session_state.patient."""
    pending = st.session_state.pop("pending_patient", None)
    if pending:  # set by select_patient; widget values can only change before the widgets are drawn
        patient_id, dataset = pending
        st.session_state.sel_dataset = next(label for label, key in DATASETS.items() if key == dataset)
        st.session_state.sel_search = ""
        st.session_state[f"sel_patient_{dataset}"] = patient_id
    with st.sidebar:
        st.subheader("Patient", anchor=False)
        name = st.selectbox("Dataset", list(DATASETS), key="sel_dataset")
        dataset = DATASETS[name]
        search = st.text_input("Search by patient id", key="sel_search", placeholder="e.g. cleveland-01 or 98",
                               max_chars=40).strip()
        try:
            page = cached_get("/patients", (("dataset", dataset), ("search", search or None), ("limit", 200)))
        except ApiError as error:
            show_error(error)
            st.session_state.patient = None
            return None
        items = page["items"]
        if not items:
            st.info("No patient matches this search." if search else "No patients in this dataset yet.",
                    icon=":material/person_search:")
            st.session_state.patient = None
            return None
        by_id = {p["patient_id"]: p for p in items}
        chosen = st.selectbox("Patient id", list(by_id), key=f"sel_patient_{dataset}")
        patient = by_id[chosen]
        st.caption(f"{page['total']:,} match" + (f" · first {len(items)} listed" if page["total"] > len(items) else ""))
        tags = [f":gray-badge[{patient['dataset_name']}]", f":gray-badge[{patient['sex']}]"]
        if patient["is_synthetic"]:
            tags.append(":orange-badge[synthetic]")
        st.markdown(" ".join(tags))
    st.session_state.patient = patient
    return patient


def select_patient(patient_id: str, dataset: str) -> None:
    """Make another patient the sidebar selection from the next run on (usable as a callback)."""
    st.session_state.pending_patient = (patient_id, dataset)


def flash(message: str) -> None:
    """A success message that survives st.rerun(); shown by show_flash() at the top of the next run."""
    st.session_state.flash = message


def show_flash() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message, icon=":material/check_circle:")


def current_patient() -> dict[str, Any]:
    """The selected patient, or stop the page with a note when there is none."""
    patient = st.session_state.get("patient")
    if not patient:
        st.info("Choose a patient in the sidebar.", icon=":material/person_search:")
        st.stop()
    return patient


def not_applicable(message: str) -> None:
    st.info(message, title="Not available for this patient", icon=":material/info:")


def parameter_table(parameters: dict[str, dict[str, Any]], names: list[str] | None = None) -> pd.DataFrame:
    """Twin parameters as rows, with value, unit, source and where the value comes from."""
    rows = []
    for name, p in parameters.items():
        if names is not None and name not in names:
            continue
        value = p["value"]
        if isinstance(value, float):
            value = round(value, 4)
        rows.append({
            "Parameter": name,
            "Value": "—" if p["source"] == "unavailable" or value is None else str(value),
            "Unit": p.get("unit") or "",
            "Source": SOURCE_TEXT.get(p["source"], p["source"]),
            "From": p.get("source_dataset") or "",
            "Note": p.get("note") or "",
        })
    return pd.DataFrame(rows)
