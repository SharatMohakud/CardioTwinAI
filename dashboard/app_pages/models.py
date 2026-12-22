"""Model performance: stored test metrics of the risk and ECG models, as the evaluation scripts wrote them."""
import pandas as pd
import streamlit as st

from dashboard import charts, ui
from dashboard.api_client import ApiError

try:
    evaluation = ui.cached_get("/analytics/models")
except ApiError as error:
    ui.show_error(error)
    st.stop()

st.caption("All numbers are from the held-out test sets, read from docs/model_evaluation through the API. "
           "Nothing is recomputed here.")
model = st.segmented_control("Model", ["Cardiac risk", "ECG"], default="Cardiac risk", required=True,
                             key="models_choice")


def figure(name: str, caption: str, alt: str) -> None:
    if name in evaluation.get("figures", []):
        try:
            st.image(ui.cached_bytes(f"/analytics/figures/{name}"), caption=caption, alt=alt)
        except ApiError as error:
            ui.show_error(error)


if model == "Cardiac risk":
    card, metrics = evaluation["cardiac_risk"]["card"], evaluation["cardiac_risk"]["metrics"]
    if not card:
        st.info("The risk model has not been evaluated yet.", icon=":material/info:")
        st.stop()
    test = card["test"]
    st.markdown(f"**{card['model_name']} {card['model_version']}** · features `{card['variant']}` · "
                f"trained {card['trained_at'][:10]} · threshold {card['threshold']}  \n{card['intended_use']}")
    st.info(ui.UCI_CAVEAT, icon=":material/groups:")
    with st.grid(6, gap="small"):
        st.metric("ROC-AUC", f"{test['roc_auc']:.3f}", border=True,
                  help=f"95% CI {test['roc_auc_95ci'][0]}–{test['roc_auc_95ci'][1]}")
        st.metric("Recall", f"{test['recall']:.3f}", border=True, help="Share of patients with disease found")
        st.metric("Precision", f"{test['precision']:.3f}", border=True)
        st.metric("F1", f"{test['f1']:.3f}", border=True)
        st.metric("Accuracy", f"{test['accuracy']:.3f}", border=True)
        st.metric("Brier", f"{test['brier']:.3f}", border=True, help="Lower is better calibrated")
    left, right = st.columns([2, 3])
    with left.card("Confusion matrix", caption=f"{test['records']} test records, {test['with_disease']} with disease"):
        st.plotly_chart(charts.confusion_matrix(test["confusion"]),
                        alt=f"{test['confusion']['tp']} true positives, {test['confusion']['fn']} missed, "
                            f"{test['confusion']['fp']} false alarms, {test['confusion']['tn']} true negatives")
    comparison = (metrics or {}).get("test", {}).get(card["variant"], {})
    with right.card("All four models, same features", caption="Test set; the saved model was chosen on "
                                                               "cross-validation, not on these numbers"):
        if comparison:
            st.plotly_chart(charts.metric_bars(comparison, ["roc_auc", "recall", "precision", "f1"], "Score"),
                            alt="Test ROC-AUC, recall, precision and F1 of the four candidate risk models")
    sites = (metrics or {}).get("per_site", {}).get(card["variant"]) or (metrics or {}).get("per_site", {}).get("main")
    if sites:
        with st.card("By hospital", caption="Test records per site; small sites have wide uncertainty"):
            frame = pd.DataFrame([{"site": s, **{k: v for k, v in m.items() if k != "confusion"}}
                                  for s, m in sites.items()])
            st.dataframe(frame, hide_index=True, alt="Test metrics of the risk model for each hospital")
    figure("roc_and_calibration", "ROC and calibration curves (from the Phase 4 evaluation)",
           "ROC curves and calibration of the risk models on the test set")
    figure("logistic_coefficients", "Logistic regression coefficients", "Which inputs raise or lower the risk")
else:
    card, metrics = evaluation["ecg"]["card"], evaluation["ecg"]["metrics"]
    if not card:
        st.info("The ECG model has not been evaluated yet.", icon=":material/info:")
        st.stop()
    test = metrics["test"]
    st.markdown(f"**{card['model_name']} {card['model_version']}** · trained {card['trained_at'][:10]}  \n"
                f"{card['intended_use']}")
    with st.grid(4, gap="small"):
        st.metric("Macro ROC-AUC", f"{test['macro_auc']:.3f}", border=True,
                  help=f"95% CI {test['macro_auc_95ci'][0]}–{test['macro_auc_95ci'][1]}")
        st.metric("Macro F1", f"{test['macro_f1']:.3f}", border=True)
        st.metric("Test ECGs", f"{test['records']:,}", border=True, help=f"From {test['patients']:,} patients")
        st.metric("All classes right", f"{test['all_classes_correct']:.1%}", border=True,
                  help="ECGs where every class decision was correct")
    classes = test["classes"]
    st.plotly_chart(charts.metric_bars(classes, ["roc_auc", "precision", "recall", "f1"], "Score"),
                    alt="Per-class ECG test metrics; HYP is the weakest class")
    st.markdown("**Confusion per class** (each class is a yes/no decision at its own threshold)")
    with st.grid(5, gap="small"):
        for name, values in classes.items():
            with st.container(border=True):
                st.caption(f"{name} · threshold {values['threshold']} · {values['positives']} positives")
                st.plotly_chart(charts.confusion_matrix(values["confusion"], "no", "yes"), key=f"cm_{name}",
                                alt=f"{name}: {values['confusion']['tp']} found, {values['confusion']['fn']} missed, "
                                    f"{values['confusion']['fp']} false alarms")
    figure("ecg_results", "ROC curves and false alarms by age (from the Phase 5 evaluation)",
           "ECG model ROC curves per class and false alarm rate by age group")
    figure("ecg_confusion", "Confusion matrices", "ECG model confusion matrices per class")
