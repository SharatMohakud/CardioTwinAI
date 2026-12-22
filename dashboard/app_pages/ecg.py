"""ECG analysis: 12-lead viewer with R-peaks, model class probabilities, heart rate and variability, uploads."""
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

client = ui.get_client()
patient = ui.current_patient()
pid, dataset = patient["patient_id"], patient["dataset"]

try:
    thresholds = ui.cached_get("/analytics/models")["ecg"]["card"]["thresholds"]
except (ApiError, KeyError, TypeError):
    thresholds = {}


def show_analysis(result: dict) -> None:
    with st.grid(4, gap="small"):
        st.metric("Heart rate", "—" if result["heart_rate_bpm"] is None else f"{result['heart_rate_bpm']:.0f} bpm",
                  border=True, help="Measured from lead II of the first 10 seconds")
        st.metric("SDNN", "—" if result["hrv"]["sdnn_ms"] is None else f"{result['hrv']['sdnn_ms']:.0f} ms",
                  border=True, help="Variability of the beat-to-beat intervals (measured; 10 s is very short)")
        st.metric("RMSSD", "—" if result["hrv"]["rmssd_ms"] is None else f"{result['hrv']['rmssd_ms']:.0f} ms",
                  border=True, help="Typical change between neighbouring beat intervals (measured)")
        st.metric("Signal quality", result["quality"]["status"], border=True,
                  help="; ".join(result["quality"]["issues"]) or "No quality problems found")
    if result["quality"]["issues"]:
        st.warning("Signal quality issues: " + "; ".join(result["quality"]["issues"]) +
                   ". Treat the numbers on this page with care.", icon=":material/warning:")
    classes = ", ".join(result["predicted_classes"]) or "none above its threshold"
    st.markdown(f"**Model classes:** {classes} {ui.source_label('predicted')}  \n"
                f"Model: {result['model_name']} {result['model_version']}")
    st.plotly_chart(charts.class_probabilities(result["probabilities"], thresholds),
                    alt=f"ECG model class probabilities; classes above threshold: {classes}")
    st.caption("NORM normal · MI myocardial infarction · STTC ST/T change · CD conduction disturbance · "
               "HYP hypertrophy. " + result.get("disclaimer", ""))


st.subheader(f"Stored ECGs of patient {pid}", anchor=False)
if dataset not in ui.ECG_DATASETS:
    ui.not_applicable(f"{patient['dataset_name']} has no stored ECG signals. Choose a PTB-XL patient in the "
                      "sidebar, or upload an ECG below.")
else:
    try:
        history = ui.cached_get(f"/patients/{pid}/measurements", (("dataset", dataset),))
    except ApiError as error:
        ui.show_error(error)
        history = []
    if history:
        recordings = {e["record_id"]: e.get("recorded_at") for e in reversed(history)}  # newest first
        ecg_id = st.selectbox("ECG", list(recordings), key=f"ecg_pick_{pid}",
                              format_func=lambda r: f"ECG {r} · {(recordings[r] or 'no date')[:16].replace('T', ' ')}")
        try:
            with st.spinner("Reading the signal and running the ECG model..."):
                signal = ui.cached_get(f"/ecg/records/{ecg_id}/signal")
                analysis = ui.cached_post(f"/ecg/records/{ecg_id}/analysis")
        except ApiError as error:
            ui.show_error(error)
        else:
            with st.card("12-lead ECG", icon=":material/ecg:",
                         caption=f"First {signal['seconds']:.0f} s at {signal['sampling_rate']} Hz · measured · "
                                 f"{len(signal['r_peaks_s'])} R-peaks marked (lead II)"):
                st.plotly_chart(charts.ecg_leads(signal), key=f"ecg_plot_{ecg_id}",
                                alt=f"Twelve ECG leads of record {ecg_id} with {len(signal['r_peaks_s'])} R-peaks marked")
            show_analysis(analysis["result"])

st.subheader("Upload an ECG", anchor=False)
st.caption("A WFDB record (.hea and .dat of the same name) or a NumPy .npy array of shape (samples, 12) in mV, "
           "leads I, II, III, aVR, aVL, aVF, V1–V6. At most 5 MB per file, at least 5 seconds. "
           "The files are saved on the API server under data/uploads/ecg/ and recorded in the database.")
with st.form("ecg_upload"):
    files = st.file_uploader("ECG files", type=["hea", "dat", "npy"], accept_multiple_files=True)
    left, right = st.columns(2)
    rate = left.number_input("Sampling rate (Hz, needed for .npy)", min_value=50, max_value=2000, value=None)
    link = right.toggle(f"Link to patient {pid}", value=False)
    submitted = st.form_submit_button("Upload and analyse", icon=":material/upload_file:", type="primary")
if submitted:
    if not files:
        st.warning("Choose one .npy file, or one .hea and one .dat file.", icon=":material/warning:")
    else:
        data = {}
        if rate:
            data["sampling_rate"] = str(rate)
        if link:
            data["patient_id"] = pid
        try:
            with st.spinner("Uploading and analysing..."):
                upload = client.post("/ecg/uploads", files=[("files", (f.name, f.getvalue())) for f in files],
                                     data=data)
        except ApiError as error:
            ui.show_error(error)
        else:
            ui.refresh()
            st.success(f"Stored as upload {upload['upload_id']} ({upload['file_format']}, {upload['leads']} leads, "
                       f"{upload['samples'] / upload['sampling_rate']:.1f} s).", icon=":material/check_circle:")
            show_analysis(upload["result"])
