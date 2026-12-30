from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config import (
    LOW_RISK_THRESHOLD, ELEVATED_RISK_THRESHOLD, REPORT_FILENAME,
)

DISCLAIMER = (
    "This tool screens sustained-vowel acoustic dysphonia biomarkers only. "
    "It does NOT assess kinematic limb/hand tremor, it is NOT a clinical diagnosis, "
    "and it is NOT error-free. Results are probabilistic screening indicators "
    "to be reviewed by a qualified clinician."
)


def clinical_disclaimer():
    st.error(DISCLAIMER, icon="⚠️")


def risk_zone_badge(probability: float) -> Dict[str, str]:
    """Return zone label, CSS class and recommendation text for a PD probability."""
    if probability < LOW_RISK_THRESHOLD:
        zone = "Low Acoustic Risk"
        css = "zone-low"
        rec = "Routine follow-up as advised by your clinician."
    elif probability < ELEVATED_RISK_THRESHOLD:
        zone = "Borderline–Inconclusive"
        css = "zone-borderline"
        rec = "Result is inconclusive — repeat recording or consult a clinician."
    else:
        zone = "Elevated Acoustic Risk"
        css = "zone-elevated"
        rec = "Elevated acoustic risk — share this report with a neurologist."
    return {"zone": zone, "css": css, "rec": rec}


def zone_color(zone: str) -> str:
    return {
        "Low Acoustic Risk": "#2e9e6b",
        "Borderline–Inconclusive": "#e8a33d",
        "Elevated Acoustic Risk": "#c0392b",
    }.get(zone, "#6c757d")


def probability_gauge(probability: float, threshold: float | None = None) -> go.Figure:
    """Gauge showing PD probability with the three clinical zones."""
    thr = threshold if threshold is not None else 0.5
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Screening probability of Parkinson's (%)", "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": zone_color(risk_zone_badge(probability)["zone"])},
            "steps": [
                {"range": [0, LOW_RISK_THRESHOLD * 100], "color": "#dcf7ea"},
                {"range": [LOW_RISK_THRESHOLD * 100, ELEVATED_RISK_THRESHOLD * 100], "color": "#fdecc8"},
                {"range": [ELEVATED_RISK_THRESHOLD * 100, 100], "color": "#f7d7d2"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 2},
                "value": thr * 100,
            },
        },
    ))
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=220)
    return fig


def feature_bar_chart(features: Dict[str, float], reference: Optional[Dict[str, float]] = None) -> go.Figure:
    """Horizontal bar chart of extracted features, optionally vs dataset reference values."""
    names = list(features.keys())
    values = [features[n] for n in names]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker_color="#4a90d9",
        hovertemplate="%{y}: %{x:.4g}<extra></extra>",
    ))
    if reference:
        fig.add_trace(go.Bar(
            x=[reference.get(n, np.nan) for n in names],
            y=names, orientation="h",
            name="Dataset mean",
            marker_color="#c9d6ea",
            opacity=0.6,
            hovertemplate="%{y}: dataset mean %{x:.4g}<extra></extra>",
        ))
    fig.update_layout(
        margin=dict(l=120, r=20, t=30, b=30),
        height=min(400, 24 * len(names) + 100),
        barmode="overlay",
        yaxis={"autorange": "reversed"},
        xaxis_title="Feature value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def shap_waterfall(shap_values, feature_names, base_value, max_display: int = 12) -> go.Figure:
    """Simple waterfall-style Plotly figure of SHAP contributions."""
    order = np.argsort(np.abs(shap_values))[::-1][:max_display]
    feats = [feature_names[i] for i in order]
    vals = [float(shap_values[i]) for i in order]
    colors = ["#c0392b" if v > 0 else "#2e9e6b" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h",
        marker_color=colors,
        hovertemplate="%{y}: %{x:+.4g}<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1, line_color="black")
    fig.update_layout(
        title=f"SHAP contributions (base value {base_value:.3f})",
        margin=dict(l=120, r=20, t=50, b=40),
        height=min(400, 24 * len(feats) + 120),
        xaxis_title="Impact on PD probability",
        yaxis={"autorange": "reversed"},
    )
    return fig


def report_download_button(buffer: bytes, filename: str = REPORT_FILENAME, label: str | None = None):
    st.download_button(
        label=label or "📥 Download screening report (.docx)",
        data=buffer,
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )


def patient_form() -> Dict:
    st.subheader("Patient / session details")
    col1, col2, col3 = st.columns(3)
    with col1:
        patient_name = st.text_input("Patient name (optional)", placeholder="e.g. Jane Doe")
        clinic_id = st.text_input("Clinic / subject ID (optional)", placeholder="e.g. SUBJ-001")
    with col2:
        recorder = st.text_input("Recorded by (optional)", placeholder="clinician / self")
        device = st.text_input("Device / microphone (optional)", placeholder="e.g. laptop built-in")
    with col3:
        vowel = st.selectbox("Sustained vowel", options=["/a/", "/e/", "/i/", "/o/", "/u/"], index=0)
        takes = st.number_input("Number of takes recorded", min_value=1, max_value=6, value=3, step=1)
    notes = st.text_area("Notes (optional)", placeholder="medication state, time of day, etc.")
    return {
        "patient_name": patient_name,
        "clinic_id": clinic_id,
        "recorder": recorder,
        "device": device,
        "vowel": vowel,
        "takes": int(takes),
        "notes": notes,
    }


def research_disclaimer():
    st.warning(
        "Research & ML Lab mode is for exploratory model development only. "
        "All metrics are computed under strict subject-disjoint cross-validation; "
        "no patient appears in both training and test folds. "
        "This is not a clinical diagnostic device.",
        icon="🧪",
    )
