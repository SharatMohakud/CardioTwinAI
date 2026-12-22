"""Plotly figures for the dashboard. Pure functions of API data, so they can be tested without Streamlit.

One visual language for where a value comes from, used on every page:
measured = solid, predicted = outlined, simulated = dashed, imputed = hatched, unavailable = not drawn
(listed as text instead). Each mark also carries the source in its hover text and legend, so the
meaning never depends on colour alone.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

SOURCE_STYLE = {
    "measured": {"dash": "solid", "pattern": "", "outlined": False},
    "predicted": {"dash": "solid", "pattern": "", "outlined": True},
    "simulated": {"dash": "dash", "pattern": "", "outlined": True},
    "imputed": {"dash": "dot", "pattern": "/", "outlined": False},
}
SEVERITY_SYMBOL = {"info": "circle", "warning": "triangle-up", "critical": "x"}
SEVERITY_ORDER = ["info", "warning", "critical"]


def _layout(fig: go.Figure, height: int, **extra: Any) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10}, **extra)
    return fig


def bar_style(source: str) -> dict[str, Any]:
    """Marker settings for a bar of the given source."""
    style = SOURCE_STYLE.get(source, SOURCE_STYLE["measured"])
    marker: dict[str, Any] = {"line": {"width": 2}}
    if style["outlined"]:
        marker["opacity"] = 0.35
    if style["pattern"]:
        marker["pattern"] = {"shape": style["pattern"]}
    if source == "simulated":
        marker["pattern"] = {"shape": "x", "solidity": 0.2}
    return marker


def risk_gauge(probability: float, threshold: float = 0.5, source: str = "predicted") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(probability * 100, 1),
        number={"suffix": "%"},
        title={"text": "Risk" if source == "predicted" else f"Risk ({source})", "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"thickness": 0.35},
            "steps": [{"range": [0, threshold * 100], "color": "rgba(100,116,139,0.15)"},
                      {"range": [threshold * 100, 100], "color": "rgba(100,116,139,0.35)"}],
            "threshold": {"line": {"width": 3}, "thickness": 0.8, "value": threshold * 100},
        },
    ))
    return _layout(fig, 260)


def factor_bars(top_features: Sequence[Mapping[str, Any]]) -> go.Figure:
    """Contribution of each input to the log-odds; the label says whether it raises or lowers the risk."""
    rows = list(reversed(top_features))
    labels = [f"{r['feature']} = {r['value']}" for r in rows]
    fig = go.Figure(go.Bar(
        x=[r["contribution"] for r in rows], y=labels, orientation="h",
        text=[r["effect"] for r in rows], textposition="auto",
        hovertemplate="%{y}<br>%{x:+.3f} log-odds (%{text} the risk)<extra></extra>",
        marker=bar_style("predicted"),
    ))
    fig.add_vline(x=0, line_width=1)
    return _layout(fig, 60 + 28 * len(rows), xaxis_title="Contribution to log-odds (model explanation)")


def baseline_vs_scenario(baseline: float | None, scenario: float | None) -> go.Figure:
    fig = go.Figure()
    for name, value, source in [("Baseline", baseline, "predicted"), ("What-if", scenario, "simulated")]:
        if value is None:
            continue
        fig.add_bar(x=[f"{name} ({source})"], y=[value], name=f"{name} ({source})", marker=bar_style(source),
                    text=[f"{value:.1%}"], textposition="outside",
                    hovertemplate=f"{name}: %{{y:.1%}} ({source})<extra></extra>")
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Predicted risk")
    return _layout(fig, 300, showlegend=False)


def sensitivity_curve(points: Sequence[Mapping[str, Any]], parameter: str, current: float | None) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[p["value"] for p in points], y=[p["probability"] for p in points], mode="lines+markers",
        name="simulated", line={"dash": "dash"},
        hovertemplate=f"{parameter} = %{{x}}<br>risk %{{y:.1%}} (simulated)<extra></extra>",
    ))
    if current is not None:
        fig.add_vline(x=current, line_dash="dot", annotation_text="current (measured)")
    fig.update_yaxes(tickformat=".0%", title="Predicted risk (simulated)")
    fig.update_xaxes(title=parameter)
    return _layout(fig, 320)


def history_lines(history: Sequence[Mapping[str, Any]], parameters: Sequence[str],
                  units: Mapping[str, str | None]) -> go.Figure:
    """Measured values over time: one small chart per parameter, solid lines."""
    shown = [p for p in parameters if any(e["values"].get(p) is not None for e in history)]
    fig = make_subplots(rows=max(1, len(shown)), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{p} ({units.get(p) or '-'})" for p in shown])
    dated = all(e.get("recorded_at") for e in history)
    for row, parameter in enumerate(shown, start=1):
        points = [(e.get("recorded_at") if dated else e["record_id"], e["values"].get(parameter)) for e in history]
        points = [(x, y) for x, y in points if y is not None]
        fig.add_scatter(x=[x for x, _ in points], y=[y for _, y in points], mode="lines+markers",
                        name=parameter, line={"dash": "solid"}, row=row, col=1,
                        hovertemplate=f"{parameter}: %{{y}} (measured)<br>%{{x}}<extra></extra>")
    return _layout(fig, 90 + 170 * max(1, len(shown)), showlegend=False)


def ecg_leads(signal: Mapping[str, Any]) -> go.Figure:
    """Twelve leads stacked, with R-peaks (lead II) marked on every lead."""
    leads = signal["leads"]
    rate = signal["sampling_rate"]
    names = list(leads)
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.008)
    for row, name in enumerate(names, start=1):
        values = leads[name]
        fig.add_scatter(x=[i / rate for i in range(len(values))], y=values, mode="lines", name=name,
                        line={"width": 1}, row=row, col=1,
                        hovertemplate=f"lead {name}<br>%{{x:.2f}} s, %{{y:.2f}} mV<extra></extra>")
        fig.update_yaxes(title_text=name, title_standoff=2, showticklabels=False, row=row, col=1)
    peaks = signal["r_peaks_s"]
    # One dotted line per R-peak across all leads, added in one go (add_vline per subplot is very slow).
    fig.update_layout(shapes=[{"type": "line", "xref": "x", "yref": "paper", "x0": p, "x1": p, "y0": 0, "y1": 1,
                               "line": {"width": 1, "dash": "dot"}, "opacity": 0.5} for p in peaks])
    lead_ii = leads.get("II", [])
    if peaks and lead_ii:
        row = names.index("II") + 1
        y = [lead_ii[min(len(lead_ii) - 1, int(round(p * rate)))] for p in peaks]
        fig.add_scatter(x=peaks, y=y, mode="markers", name="R-peak", marker={"symbol": "triangle-down", "size": 9},
                        row=row, col=1, hovertemplate="R-peak %{x:.2f} s<extra></extra>")
    fig.update_xaxes(title_text="seconds", row=len(names), col=1)
    return _layout(fig, 60 * len(names) + 60, showlegend=False)


def class_probabilities(probabilities: Mapping[str, float], thresholds: Mapping[str, float]) -> go.Figure:
    names = list(probabilities)
    flagged = [probabilities[n] >= thresholds.get(n, 0.5) for n in names]
    fig = go.Figure(go.Bar(
        x=names, y=[probabilities[n] for n in names], marker=bar_style("predicted"),
        text=[f"{probabilities[n]:.0%}{' ≥ threshold' if f else ''}" for n, f in zip(names, flagged)],
        textposition="outside", hovertemplate="%{x}: %{y:.1%} (predicted)<extra></extra>",
    ))
    fig.add_scatter(x=names, y=[thresholds.get(n, 0.5) for n in names], mode="markers", name="threshold",
                    marker={"symbol": "line-ew-open", "size": 30, "line": {"width": 3}},
                    hovertemplate="%{x} threshold %{y:.2f}<extra></extra>")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="Probability (predicted)")
    return _layout(fig, 300, showlegend=False)


def events_timeline(events: Sequence[Mapping[str, Any]]) -> go.Figure:
    """One marker per event; the shape and the label carry the severity, not only the colour."""
    fig = go.Figure()
    for severity in SEVERITY_ORDER:
        rows = [e for e in events if e["severity"] == severity]
        if not rows:
            continue
        fig.add_scatter(
            x=[e.get("measured_at") or e.get("created_at") for e in rows],
            y=[e.get("parameter") or e["event_type"] for e in rows],
            mode="markers", name=severity, marker={"symbol": SEVERITY_SYMBOL[severity], "size": 13},
            text=[e["message"] for e in rows],
            hovertemplate=f"{severity}: %{{text}}<br>%{{x}}<extra></extra>",
        )
    fig.update_xaxes(title="Measured at (or checked at, when undated)")
    return _layout(fig, 340, legend={"orientation": "h", "y": 1.12})


def class_balance_uci(by_site: Mapping[str, Mapping[str, int]]) -> go.Figure:
    sites = list(by_site)
    fig = go.Figure()
    fig.add_bar(x=sites, y=[by_site[s]["with_disease"] for s in sites], name="with disease")
    fig.add_bar(x=sites, y=[by_site[s]["records"] - by_site[s]["with_disease"] for s in sites],
                name="without disease", marker={"pattern": {"shape": "/"}})
    return _layout(fig, 300, barmode="stack", yaxis_title="Records", legend={"orientation": "h", "y": 1.15})


def class_balance_ptbxl(superclasses: Mapping[str, int]) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(superclasses), y=list(superclasses.values()), text=list(superclasses.values()),
                           textposition="outside"))
    return _layout(fig, 300, yaxis_title="ECG records (one record can have several classes)")


def confusion_matrix(confusion: Mapping[str, int], negative: str = "no disease", positive: str = "disease") -> go.Figure:
    z = [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"predicted {negative}", f"predicted {positive}"], y=[f"true {negative}", f"true {positive}"],
        text=[[str(v) for v in row] for row in z], texttemplate="%{text}", showscale=False,
        colorscale="Teal", hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="true")
    fig.update_xaxes(side="top", tickangle=0, title="predicted")
    fig.update_traces(x=[negative, positive], y=[negative, positive], hovertemplate="true %{y}, predicted %{x}: %{z}<extra></extra>")
    return _layout(fig, 240)


def metric_bars(rows: Mapping[str, Mapping[str, float]], metrics: Sequence[str], title: str) -> go.Figure:
    names = list(rows)
    fig = go.Figure()
    for metric in metrics:
        fig.add_bar(x=names, y=[rows[n].get(metric) for n in names], name=metric,
                    hovertemplate=f"%{{x}} {metric}: %{{y:.3f}}<extra></extra>")
    fig.update_yaxes(range=[0, 1], title=title)
    return _layout(fig, 320, barmode="group", legend={"orientation": "h", "y": 1.15})


def trace_steps(trace: Sequence[Mapping[str, Any]]) -> go.Figure:
    rows = list(reversed(trace))
    fig = go.Figure(go.Bar(
        x=[r.get("ms", 0) for r in rows], y=[r["step"] for r in rows], orientation="h",
        text=[f"{r.get('ms', 0):.0f} ms · {r.get('status', '')}" for r in rows], textposition="auto",
        hovertemplate="%{y}: %{x:.1f} ms<extra></extra>",
    ))
    return _layout(fig, 60 + 32 * len(rows), xaxis_title="Milliseconds")
