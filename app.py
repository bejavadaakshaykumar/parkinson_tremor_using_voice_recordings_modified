from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib

try:
    import shap  # type: ignore
except Exception:  # pragma: no cover - shap is optional at import time
    shap = None

from config import (
    BASE_DIR, DATA_PATH, ARTIFACTS_DIR, TEMP_WAV_DIR,
    TARGET_COL, NAME_COL, PATIENT_COL,
    FEATURES_MODEL_A, FEATURES_MODEL_B, ALL_FEATURES,
    LOW_RISK_THRESHOLD, ELEVATED_RISK_THRESHOLD,
    MAX_TAKES, MIN_PASSES_REQUIRED, REPORT_FILENAME,
    MODEL_A_ARTIFACT, MODEL_B_ARTIFACT, METRICS_ARTIFACT,
)
from data_loader import load_data, get_patient_ids, recordings_per_patient
from audio_features import extract_features_from_wav, evaluate_takes, aggregate_features
from ml_pipeline import (
    run_full_benchmark, train_final_model, _apply_platt, wilson_ci,
)
from ui_components import (
    clinical_disclaimer, risk_zone_badge, zone_color, probability_gauge,
    feature_bar_chart, shap_waterfall, report_download_button, patient_form,
    research_disclaimer, DISCLAIMER,
)
from report_generator import generate_report

st.set_page_config(
    page_title="Parkinson's Voice Screening",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .zone-badge {
        display: inline-block; padding: 6px 14px; border-radius: 12px;
        color: #ffffff; font-weight: 700; font-size: 1.1rem; letter-spacing: 0.4px;
    }
    .zone-low { background: #2e9e6b; }
    .zone-borderline { background: #e8a33d; }
    .zone-elevated { background: #c0392b; }
    .big-prob { font-size: 2.6rem; font-weight: 800; }
    .muted { color: #6c757d; font-size: 0.9rem; }
    .block-container { padding-top: 1.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return load_data()


@st.cache_resource(show_spinner=False)
def load_artifact(path: Path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def dataset_means() -> dict[str, float]:
    df = load_dataset()
    return {f: float(df[f].mean()) for f in ALL_FEATURES if f in df.columns}


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_from_artifact(artifact: dict, feature_values: dict[str, float]):
    """Return (probability, threshold) or (None, None) if features unusable."""
    model = artifact["base_model"]
    platt = artifact["platt"]
    threshold = float(artifact["threshold"])
    features = list(artifact["features"])

    missing = [f for f in features if f not in feature_values]
    if missing:
        return None, None, f"Missing features: {', '.join(missing)}"

    x = np.array([[float(feature_values[f]) for f in features]], dtype=float)
    if not np.all(np.isfinite(x)):
        bad = [f for f in features if not np.isfinite(feature_values.get(f, np.nan))]
        return None, None, f"Non-numeric feature(s): {', '.join(bad)}"

    raw = model.predict_proba(x)[:, 1]
    prob = float(_apply_platt(platt, raw)[0])
    return prob, threshold, None


def shap_explanation(artifact: dict, x_row: np.ndarray, feature_names: list[str]):
    """SHAP waterfall data for a single-row prediction, best-effort."""
    if shap is None:
        return None
    try:
        model = artifact["base_model"]
        base_estimator = model.estimators_[0]  # HistGradientBoosting
        explainer = shap.TreeExplainer(base_estimator)
        sv = explainer.shap_values(x_row)
        sv = np.asarray(sv)
        if sv.ndim == 2:
            sv_row = sv[0]
        else:
            sv_row = sv
        base_value = float(getattr(explainer, "expected_value", 0.0))
        return sv_row, base_value
    except Exception:
        return None


def build_report_bytes(
    patient_details: dict,
    result: dict,
    features: dict[str, float],
    model_label: str,
) -> bytes:
    buffer = BytesIO()
    generate_report(
        patient_details=patient_details,
        result=result,
        features=features,
        model_label=model_label,
        output_path=buffer,
    )
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# UI fragments
# ---------------------------------------------------------------------------

def render_metric_card(title: str, value: str, delta: str | None = None):
    st.metric(title, value, delta=delta)


def metrics_table_with_ci(metrics: dict, label: str, n_pos: int, n_neg: int):
    """Render recording/subject-level metrics with Wilson 95% CIs where counts allow."""
    sens = metrics.get("sensitivity", float("nan"))
    spec = metrics.get("specificity", float("nan"))
    sens_ci = wilson_ci(int(metrics.get("tp", 0)), n_pos) if n_pos else (float("nan"), float("nan"))
    spec_ci = wilson_ci(int(metrics.get("tn", 0)), n_neg) if n_neg else (float("nan"), float("nan"))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Balanced accuracy", f"{metrics.get('balanced_accuracy', float('nan')):.3f}")
        st.metric("Sensitivity (recall)", f"{sens:.3f}",
                  delta=f"Wilson 95% CI [{sens_ci[0]:.3f}, {sens_ci[1]:.3f}]" if n_pos else None)
    with col2:
        st.metric("Specificity", f"{spec:.3f}",
                  delta=f"Wilson 95% CI [{spec_ci[0]:.3f}, {spec_ci[1]:.3f}]" if n_neg else None)
        st.metric("Macro F1", f"{metrics.get('macro_f1', float('nan')):.3f}")
    with col3:
        st.metric("ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.3f}")
        st.metric("Brier score", f"{metrics.get('brier', float('nan')):.3f}")
        st.metric("ECE (calibration)", f"{metrics.get('ece', float('nan')):.3f}")


def patient_screening_tab(df: pd.DataFrame):
    st.header("🩺 Patient Screening — Sustained-Vowel Acoustic Screening")
    st.caption("Record or upload sustained-vowel (/a/) audio. This tool screens acoustic dysphonia "
               "biomarkers only — it is not a clinical diagnosis and is not error-free.")

    patient_details = patient_form()

    st.subheader("1) Audio input")
    input_mode = st.radio(
        "Input method",
        ["Live microphone (sustain /a/ for ~3 s)", "Upload WAV file(s) (1–3 takes)"],
        horizontal=True,
    )

    take_paths: list[Path] = []

    if input_mode.startswith("Live microphone"):
        try:
            audio_bytes = st.audio_input("Record a sustained /a/ vowel")
        except Exception:
            audio_bytes = None
            st.error("Microphone input is not available in this Streamlit build — use WAV upload instead.")
        if audio_bytes is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            mic_path = TEMP_WAV_DIR / f"mic_{stamp}.wav"
            mic_path.write_bytes(audio_bytes.getvalue())
            take_paths = [mic_path]
            st.audio(audio_bytes)
            st.caption(f"Saved: {mic_path.name}")
    else:
        files = st.file_uploader(
            "Upload 1–3 sustained-vowel WAV takes (/a/ × 3 protocol)",
            type=["wav"],
            accept_multiple_files=True,
        )
        if files:
            if len(files) > MAX_TAKES:
                st.warning(f"Only the first {MAX_TAKES} takes will be used.")
                files = files[:MAX_TAKES]
            for f in files:
                p = TEMP_WAV_DIR / f.name
                p.write_bytes(f.getbuffer())
                take_paths.append(p)
            st.caption(f"{len(take_paths)} take(s) staged")

    # Quality gate preview
    quality_ok = False
    feature_values: dict[str, float] = {}
    if take_paths:
        with st.expander("🔊 Audio quality gate (per take)", expanded=True):
            take_results, overall = evaluate_takes(take_paths)
            for name, fs in take_results.items():
                ok = fs.quality.passed
                st.write(f"**{name}**: {'✅ passed' if ok else '❌ failed'}")
                for check_name, passed, detail in fs.quality.checks:
                    st.write(f"  • {check_name}: {'✅' if passed else '❌'} {detail}")
                if fs.quality.fail_reasons:
                    for reason in fs.quality.fail_reasons:
                        st.error(reason)
            quality_ok = overall.passed
            if quality_ok:
                try:
                    feature_values = aggregate_features(take_results)
                    st.success(f"Quality gate passed — {sum(1 for fs in take_results.values() if fs.quality.passed)} valid take(s).")
                except ValueError as e:
                    st.error(str(e))
                    quality_ok = False

    st.subheader("2) Run screening")
    run_btn = st.button(
        "🔍 Run acoustic screening",
        type="primary",
        disabled=not (take_paths and quality_ok),
        help="Requires at least one valid take passing the quality gate, and a trained Model B artifact.",
    )

    if run_btn:
        if not MODEL_B_ARTIFACT.exists():
            st.error(
                "Model B artifact not found. Train the models in Research & ML Lab mode first "
                "(run the full benchmark, which saves model_b.joblib)."
            )
        else:
            artifact = load_artifact(MODEL_B_ARTIFACT)
            features_b = list(artifact["features"])
            fv = {f: feature_values[f] for f in features_b if f in feature_values}
            prob, threshold, err = predict_from_artifact(artifact, fv)
            if err:
                st.error(err)
            else:
                zone = risk_zone_badge(prob)
                recommendation = zone["rec"]
                result = {
                    "zone": zone["zone"],
                    "probability": prob,
                    "threshold": threshold,
                    "recommendation": recommendation,
                }
                st.session_state["last_screening"] = {
                    "result": result,
                    "features": fv,
                    "patient_details": patient_details,
                    "model_label": "Model B (Live-Audio Matched, 16 Praat features)",
                    "timestamp": datetime.now().isoformat(),
                }

    # ---- Results panel ----
    screening = st.session_state.get("last_screening")
    if screening:
        result = screening["result"]
        features = screening["features"]
        model_label = screening["model_label"]

        st.divider()
        st.subheader("3) Screening result")
        col_g, col_b = st.columns([1, 1.4])
        with col_g:
            st.plotly_chart(probability_gauge(result["probability"], result["threshold"]), use_container_width=True)
            badge_css = {
                "Low Acoustic Risk": "zone-low",
                "Borderline–Inconclusive": "zone-borderline",
                "Elevated Acoustic Risk": "zone-elevated",
            }.get(result["zone"], "")
            st.markdown(
                f"<div class='zone-badge {badge_css}'>{result['zone']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='big-prob'>{result['probability']*100:.1f}%</div>"
                f"<div class='muted'>probability of Parkinson's acoustic pattern  •  "
                f"decision threshold {result['threshold']:.3f}</div>",
                unsafe_allow_html=True,
            )
        with col_b:
            st.write("**Recommendation:** " + result["recommendation"])
            st.write("**Model:** " + model_label)
            st.write("**Features used:** " + ", ".join(sorted(features)))
            st.caption("Probability is Platt-calibrated; threshold chosen by Youden's J on "
                       "subject-disjoint out-of-fold validation. Not a clinical diagnosis.")

        st.subheader("4) Extracted features vs dataset reference")
        ref = dataset_means()
        show_features = {f: features[f] for f in sorted(features) if f in ref}
        st.plotly_chart(feature_bar_chart(show_features, reference=ref), use_container_width=True)

        st.subheader("5) SHAP explanation (what drove this score)")
        expl = shap_explanation(
            load_artifact(MODEL_B_ARTIFACT),
            np.array([[features[f] for f in list(load_artifact(MODEL_B_ARTIFACT)["features"])]], dtype=float),
            list(load_artifact(MODEL_B_ARTIFACT)["features"]),
        )
        if expl is None:
            st.info("SHAP explanation unavailable (install shap or check model artifact).")
        else:
            sv_row, base_value = expl
            feat_names = list(load_artifact(MODEL_B_ARTIFACT)["features"])
            st.plotly_chart(shap_waterfall(sv_row, feat_names, base_value), use_container_width=True)
            st.caption("Red bars increase the estimated PD probability; green bars decrease it. "
                       "Based on the HistGradientBoosting base learner of the stacking ensemble.")

        st.subheader("6) Download screening report")
        try:
            docx_bytes = build_report_bytes(
                screening["patient_details"],
                result,
                features,
                model_label,
            )
            report_download_button(docx_bytes, label="📥 Download screening report (.docx)")
        except Exception as e:
            st.error(f"Report generation failed: {e}")

        clinical_disclaimer()


def research_lab_tab():
    st.header("🔬 Research & ML Lab — Model Development & Validation")
    research_disclaimer()

    st.subheader("A) Subject-disjoint benchmark (Model A vs Model B)")
    st.write(
        "Model A: 22 features from the UCI Parkinson's dataset (includes RPDE, DFA, spread1, "
        "spread2, D2, PPE — not extractable from live audio).  \n"
        "Model B: 16 Praat-native features extracted from live WAV audio (zero hardcoded medians).  \n"
        "All metrics: strict subject-disjoint out-of-fold validation — Leave-One-Subject-Out "
        "(32 folds) plus Repeated StratifiedGroupKFold (5 × 5 = 25 folds). SMOTE and Platt "
        "calibration are applied *inside folds only*; the decision threshold comes from "
        "Youden's J on inner-fold calibration predictions. No patient appears in both training "
        "and test data."
    )

    col_run, col_info = st.columns([1, 2])
    with col_run:
        run_benchmark = st.button("🚀 Run full benchmark & save artifacts", type="primary")
        st.caption("Estimated runtime: several minutes (32 LOSO folds + 25 SGKF folds per model).")
    with col_info:
        artifacts_exist = METRICS_ARTIFACT.exists() and MODEL_A_ARTIFACT.exists() and MODEL_B_ARTIFACT.exists()
        st.write("Artifacts on disk:", "✅ available" if artifacts_exist else "❌ not yet trained")
        if artifacts_exist:
            if st.button("🔄 Reload cached artifacts"):
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()

    if run_benchmark:
        with st.spinner("Running subject-disjoint benchmark (this may take several minutes)…"):
            t0 = time.time()
            try:
                payload = run_full_benchmark()
                st.success(f"Benchmark complete in {time.time() - t0:.1f}s. Artifacts saved to {ARTIFACTS_DIR}.")
                st.session_state["bench_payload"] = payload
            except Exception as e:
                st.error(f"Benchmark failed: {e}")
                st.exception(e)

    # ---- Metrics display ----
    st.divider()
    st.subheader("B) Model performance (dynamically computed from metrics artifact)")

    metrics = None
    if METRICS_ARTIFACT.exists():
        try:
            with open(METRICS_ARTIFACT) as f:
                metrics = json.load(f)
        except Exception as e:
            st.error(f"Could not read metrics artifact: {e}")

    if metrics:
        n_pd = metrics.get("n_pd", 0)
        n_healthy = metrics.get("n_healthy", 0)
        st.caption(f"Dataset: {metrics.get('n_recordings')} recordings × {metrics.get('n_patients')} patients "
                   f"({n_pd} PD, {n_healthy} healthy).")

        ma = metrics.get("model_a", {})
        mb = metrics.get("model_b", {})

        tab_a, tab_b, tab_c = st.tabs(["Model A (22 features)", "Model B (16 Praat features)", "Model A vs B"])
        with tab_a:
            st.write("**Recording-level OOF (subject-disjoint)**")
            metrics_table_with_ci(ma.get("recording_level", {}), "Model A", n_pd, n_healthy)
            st.write("**Subject-level (mean of recording probabilities per patient)**")
            metrics_table_with_ci(ma.get("subject_level", {}), "Model A (subject)", n_pd, n_healthy)
            st.metric("Composite selection score", f"{ma.get('composite_score', float('nan')):.3f}")
            st.write("Threshold:", f"{ma.get('threshold', float('nan')):.3f}")
            with st.expander("Feature list"):
                st.code(", ".join(ma.get("features", [])))

        with tab_b:
            st.write("**Recording-level OOF (subject-disjoint)**")
            metrics_table_with_ci(mb.get("recording_level", {}), "Model B", n_pd, n_healthy)
            st.write("**Subject-level (mean of recording probabilities per patient)**")
            metrics_table_with_ci(mb.get("subject_level", {}), "Model B (subject)", n_pd, n_healthy)
            st.metric("Composite selection score", f"{mb.get('composite_score', float('nan')):.3f}")
            st.write("Threshold:", f"{mb.get('threshold', float('nan')):.3f}")
            with st.expander("Feature list"):
                st.code(", ".join(mb.get("features", [])))

        with tab_c:
            mc = metrics.get("mcnemar", {})
            st.write("**McNemar test — Model A vs Model B (recording-level OOF predictions)**")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("b (A correct, B wrong)", mc.get("b", "—"))
            with c2: st.metric("c (B correct, A wrong)", mc.get("c", "—"))
            with c3: st.metric("chi²", f"{mc.get('chi2', float('nan')):.3f}")
            with c4: st.metric("p-value", f"{mc.get('p_value', float('nan')):.4f}")
            p_val = mc.get("p_value", 1.0)
            if p_val < 0.05:
                st.write("Difference between models is statistically significant (p < 0.05).")
            else:
                st.write("No statistically significant difference detected (p ≥ 0.05).")
    else:
        st.info("Run the benchmark above to generate metrics artifacts.")

    # ---- Data exploration ----
    st.divider()
    st.subheader("C) Dataset exploration")
    df = load_dataset()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Recordings", len(df))
        st.metric("Patients", df[PATIENT_COL].nunique())
    with col2:
        st.metric("PD recordings", int((df[TARGET_COL] == 1).sum()))
        st.metric("Healthy recordings", int((df[TARGET_COL] == 0).sum()))
    with col3:
        st.metric("PD patients", int(sum(1 for _, g in df.groupby(PATIENT_COL) if g[TARGET_COL].iloc[0] == 1)))
        st.metric("Healthy patients", int(sum(1 for _, g in df.groupby(PATIENT_COL) if g[TARGET_COL].iloc[0] == 0)))

    st.write("Recordings per patient:")
    rpp = recordings_per_patient(df)
    fig = go.Figure(go.Bar(x=list(rpp.keys()), y=list(rpp.values()), marker_color="#4a90d9"))
    fig.update_layout(xaxis_title="Patient ID", yaxis_title="Recordings", height=300,
                      margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Raw dataset preview"):
        st.dataframe(df.head(50), use_container_width=True, height=300)
        st.download_button(
            "📥 Download dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="parkinsons_dataset.csv",
            mime="text/csv",
        )

    # ---- Interactive simulation ----
    st.divider()
    st.subheader("D) Interactive simulation — what-if feature tweaks")
    st.write(
        "Pick a patient from the dataset as a baseline, adjust key acoustic features, and watch "
        "how the estimated probability and risk zone move (Model A, dataset features only — "
        "exploratory, not clinical)."
    )
    if not MODEL_A_ARTIFACT.exists():
        st.info("Train the models in section A to enable the simulation.")
    else:
        artifact_a = load_artifact(MODEL_A_ARTIFACT)
        features_a = list(artifact_a["features"])
        patient_ids = get_patient_ids(df)
        sel_patient = st.selectbox("Baseline patient", options=patient_ids)
        patient_rows = df[df[PATIENT_COL] == sel_patient]
        baseline = patient_rows[features_a].mean()

        key_features = ["MDVP:Fo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer", "NHR", "HNR", "RPDE", "DFA", "PPE"]
        key_features = [f for f in key_features if f in features_a]
        tweaked: dict[str, float] = {}
        cols = st.columns(min(4, len(key_features)))
        for i, fname in enumerate(key_features):
            with cols[i % len(cols)]:
                b = float(baseline[fname])
                tweaked[fname] = st.number_input(
                    fname,
                    value=b,
                    format="%.4g",
                    help=f"Baseline for patient {sel_patient}: {b:.4g}",
                )

        full = baseline.to_dict()
        full.update(tweaked)
        x_row = np.array([[full[f] for f in features_a]], dtype=float)
        prob_a, thr_a, err = predict_from_artifact(artifact_a, full)
        if err:
            st.error(err)
        else:
            zone = risk_zone_badge(prob_a)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.plotly_chart(probability_gauge(prob_a, thr_a), use_container_width=True)
            with c2:
                badge_css = {
                    "Low Acoustic Risk": "zone-low",
                    "Borderline–Inconclusive": "zone-borderline",
                    "Elevated Acoustic Risk": "zone-elevated",
                }.get(zone["zone"], "")
                st.markdown(f"<div class='zone-badge {badge_css}'>{zone['zone']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='big-prob'>{prob_a*100:.1f}%</div>", unsafe_allow_html=True)
                st.caption(f"threshold {thr_a:.3f}")
            with c3:
                st.write("**Changed features:**")
                for f in key_features:
                    if abs(tweaked[f] - baseline[f]) > 1e-12:
                        st.write(f"• {f}: {baseline[f]:.4g} → {tweaked[f]:.4g}")
                st.caption("All other features held at the patient's dataset mean.")

            expl = shap_explanation(artifact_a, x_row, features_a)
            if expl is not None:
                sv_row, base_value = expl
                st.plotly_chart(shap_waterfall(sv_row, features_a, base_value), use_container_width=True)

    clinical_disclaimer()


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------

def main():
    st.title("🎙️ Parkinson's Voice Screening — Acoustic Biomarker Tool")
    st.markdown(
        "Dual-mode application: **Patient Screening** (live audio → three-zone acoustic risk) "
        "and **Research & ML Lab** (subject-disjoint benchmarking, metrics, exploration)."
    )
    clinical_disclaimer()

    tab_screen, tab_lab = st.tabs(["🩺 Patient Screening", "🔬 Research & ML Lab"])

    df = load_dataset()
    with tab_screen:
        patient_screening_tab(df)
    with tab_lab:
        research_lab_tab()

    st.divider()
    st.caption(
        "This software screens sustained-vowel acoustic dysphonia biomarkers only. It does NOT "
        "assess kinematic limb/hand tremor, it is NOT a clinical diagnosis of Parkinson's "
        "disease, and it is NOT error-free. Results are probabilistic screening indicators for "
        "review by a qualified clinician. No lab names, physician names, or reference values are "
        "hardcoded; every metric is computed from the data and persisted with the model artifact."
    )


if __name__ == "__main__":
    main()
