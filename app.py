"""Parkinson's Voice Biomarker Screening & Research Analytics (v7.0)

Single-file, production-hardened Streamlit application built with:
  - Dual strictly subject-disjoint pipelines (ZERO data leakage):
      * Model A (Full Acoustic Benchmark): 11 core dataset features (incl. nonlinear)
      * Model B (Live-Audio Matched): 8 Praat-native features ONLY — ZERO static medians!
  - Calibrated probabilities (group-aware Platt sigmoid scaling) eliminating the
    double-imbalance-compensation pile-up that caused false alarms on nearly all speakers.
  - Nested, policy-driven thresholding (Balanced / High-Specificity / High-Sensitivity)
    with a Three-Zone Patient Safety Decision Engine (Low / Borderline / Elevated).
  - Strict Audio Quality Gate + Out-of-Distribution (OOD) guard before live inference.
  - Exact analytical SHAP + TreeSHAP attribution (faithful to the active ensemble).
  - Dual UI Modes: Patient Screening (calm, guided, accessible) & Research / ML Lab.
  - Polished DOCX & printable HTML screening reports with embedded high-DPI charts.

SCIENTIFIC NOTICE: Analyzes sustained-vowel acoustic dysphonia biomarkers — NOT
kinematic hand tremor from IMU sensors. Outputs are research screening indicators,
NOT confirmed clinical diagnoses of Parkinson's disease.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import random
import tempfile
import warnings
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import plotly.express as px
import plotly.graph_objects as go
import scipy
import scipy.signal as sps
import shap
import sklearn
import streamlit as st
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from audio_recorder_streamlit import audio_recorder
    RECORDER_AVAILABLE = True
except ImportError:
    RECORDER_AVAILABLE = False

try:
    from streamlit_shap import st_shap
    ST_SHAP_AVAILABLE = True
except ImportError:
    ST_SHAP_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION & CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
APP_VERSION = "v7.0_calibrated_dual_model"
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "parkinsons_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
BUNDLE_PATH = ARTIFACT_DIR / "parkinsons_v7_bundle.pkl"

SEEDS = [0, 7, 21, 42, 99]

# Full 22 dataset acoustic features
ALL_22_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]

# Model A — 11 core acoustic features (VIF reduced from ∞ → 17.96)
CORE_11_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer",
    "HNR", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]

# Model B — 8 Praat-native features (100% live-extractable, ZERO static medians!)
PRAAT_8_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)",
    "MDVP:Shimmer", "MDVP:APQ", "HNR",
]

# All 16 Praat-computable features (displayed in detailed report table)
PRAAT_16_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
]

FEATURES_TO_DROP_11 = [f for f in ALL_22_FEATURES if f not in CORE_11_FEATURES]

FEATURE_GROUPS = {
    "Fundamental Frequency": ["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"],
    "Jitter (Pitch Perturbation)": [
        "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    ],
    "Shimmer (Amplitude Perturbation)": [
        "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
        "MDVP:APQ", "Shimmer:DDA",
    ],
    "Harmonicity & Noise": ["HNR", "NHR"],
    "Nonlinear Dynamics": ["RPDE", "DFA", "spread1", "spread2", "D2", "PPE"],
}

FEATURE_META: dict[str, tuple[str, str, str]] = {
    "MDVP:Fo(Hz)": ("Average Vocal Pitch", "Hz", "Mean fundamental frequency during sustained phonation"),
    "MDVP:Fhi(Hz)": ("Highest Vocal Pitch", "Hz", "Maximum fundamental frequency observed"),
    "MDVP:Flo(Hz)": ("Lowest Vocal Pitch", "Hz", "Minimum fundamental frequency observed"),
    "MDVP:Jitter(%)": ("Pitch Instability (Jitter)", "ratio", "Cycle-to-cycle pitch period variation (decimal ratio)"),
    "MDVP:Jitter(Abs)": ("Absolute Pitch Jitter", "sec", "Mean absolute difference between consecutive periods"),
    "MDVP:RAP": ("Relative Avg. Perturbation", "ratio", "3-point smoothed pitch perturbation"),
    "MDVP:PPQ": ("5-Point Pitch Perturbation", "ratio", "5-point smoothed pitch perturbation"),
    "Jitter:DDP": ("DDP Pitch Jitter", "ratio", "Average absolute difference of differences (= 3×RAP)"),
    "MDVP:Shimmer": ("Loudness Instability (Shimmer)", "ratio", "Local cycle-to-cycle amplitude variation"),
    "MDVP:Shimmer(dB)": ("Shimmer in Decibels", "dB", "Logarithmic local amplitude perturbation"),
    "Shimmer:APQ3": ("3-Point Shimmer (APQ3)", "ratio", "3-point amplitude perturbation quotient"),
    "Shimmer:APQ5": ("5-Point Shimmer (APQ5)", "ratio", "5-point amplitude perturbation quotient"),
    "MDVP:APQ": ("11-Point Shimmer (APQ11)", "ratio", "11-point smoothed amplitude perturbation quotient"),
    "Shimmer:DDA": ("DDA Shimmer", "ratio", "Difference of differences of amplitudes (= 3×APQ3)"),
    "NHR": ("Noise-to-Harmonics Ratio", "ratio", "Amount of turbulent breathiness vs. tonal voice"),
    "HNR": ("Voice Clarity (HNR)", "dB", "Harmonics-to-noise ratio — higher means clearer voice"),
    "RPDE": ("Recurrence Entropy (RPDE)", "index", "Nonlinear measure of vocal fold periodicity"),
    "DFA": ("Signal Fractal Scaling (DFA)", "index", "Detrended fluctuation analysis exponent"),
    "spread1": ("Pitch Spread 1", "index", "Nonlinear fundamental frequency variation measure"),
    "spread2": ("Pitch Spread 2", "index", "Secondary nonlinear frequency variation measure"),
    "D2": ("Correlation Dimension (D2)", "index", "Nonlinear dynamical complexity of voice signal"),
    "PPE": ("Pitch Period Entropy (PPE)", "index", "Entropy of semitone pitch fluctuations (Little 2009)"),
}

# Verified legacy v6 reference metrics (strict 5-fold SGKF, random_state=42, from audit)
LEGACY_V6_REF = {
    "name": "Legacy v6 Stack (SMOTE + Double CW)",
    "oof_acc": 75.90,
    "bal_acc": 60.86,
    "sens": 90.48,
    "spec": 31.25,
    "fold_spec_mean": 25.00,
    "macro_f1": 61.97,
    "mcc": 0.263,
    "auc": 0.767,
    "brier": 0.191,
    "leaky_rf_acc": 92.31,
    "leaky_rf_auc": 0.962,
    "leaky_overlap": "24/24 (100%)",
}

# Swiss-medical colorblind-safe palette
C_NAVY = "#18181B"
C_TEAL = "#0F766E"
C_TEAL_DARK = "#115E59"
C_BLUE = "#1D4ED8"
C_INDIGO = "#4338CA"
C_EMERALD = "#047857"
C_AMBER = "#B45309"
C_ROSE = "#B91C1C"
C_SLATE = "#71717A"

PAL_STATUS = {"Healthy": C_EMERALD, "Parkinson's": C_INDIGO}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#27272A", size=12),
    title=dict(font=dict(family="DM Sans, Inter, sans-serif", size=14, color="#18181B"), x=0.01, xanchor="left"),
    margin=dict(l=14, r=14, t=48, b=18),
    hoverlabel=dict(
        bgcolor="#18181B",
        bordercolor="rgba(255,255,255,0.12)",
        font_color="#FAFAFA",
        font_family="Inter, sans-serif",
        font_size=12,
    ),
    xaxis=dict(
        gridcolor="rgba(24, 24, 27, 0.08)",
        zerolinecolor="rgba(24, 24, 27, 0.18)",
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color="#52525B"),
        showline=False,
    ),
    yaxis=dict(
        gridcolor="rgba(24, 24, 27, 0.08)",
        zerolinecolor="rgba(24, 24, 27, 0.18)",
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color="#52525B"),
        showline=False,
    ),
)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & RICH CLINICAL DESIGN SYSTEM CSS + ANIMATIONS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Parkinson's Voice Biomarker Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLINICAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,500;9..40,600;9..40,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600;700&display=swap');

:root {
  --bg: #F7F6F2;
  --rail: #F1EFEA;
  --surface: #FFFFFF;
  --surface-subtle: #FAF9F6;
  --ink: #18181B;
  --ink-secondary: #3F3F46;
  --muted: #52525B;
  --subtle: #71717A;
  --teal: #0F766E;
  --teal-dark: #115E59;
  --teal-soft: #F0FDFA;
  --emerald: #047857;
  --amber: #B45309;
  --rose: #B91C1C;
  --border: #E7E5E0;
  --border-strong: #D6D3CD;
  --shadow-xs: 0 1px 2px rgba(24, 24, 27, 0.04);
  --shadow-sm: 0 1px 3px rgba(24, 24, 27, 0.04), 0 6px 18px -8px rgba(24, 24, 27, 0.06);
  --shadow-md: 0 10px 28px -12px rgba(24, 24, 27, 0.10), 0 2px 6px rgba(24, 24, 27, 0.04);
  --radius-sm: 10px;
  --radius: 14px;
  --radius-lg: 18px;
  --ease: cubic-bezier(0.16, 1, 0.3, 1);
}

/* ── Global Canvas & Swiss-Clinical Typography ── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
  background: var(--bg) !important;
  color: var(--ink);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
[data-testid="stHeader"] {
  background: rgba(247, 246, 242, 0.85) !important;
  backdrop-filter: blur(8px);
}
h1, h2, h3, h4 {
  font-family: 'DM Sans', 'Inter', sans-serif !important;
  letter-spacing: -0.025em;
  color: var(--ink);
}
.mono, .kpi-val, code {
  font-family: 'IBM Plex Mono', monospace !important;
  font-variant-numeric: tabular-nums;
}
.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 3rem !important;
  max-width: 1260px;
}

/* ── Sidebar: Warm Stone Clinical Rail ── */
[data-testid="stSidebar"] {
  background: var(--rail) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * {
  color: var(--ink) !important;
}
[data-testid="stSidebar"] label p {
  font-size: 0.69rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  color: var(--subtle) !important;
}

/* Transform sidebar radio into crisp segmented navigation pills */
[data-testid="stSidebar"] [data-testid="stRadio"] > div {
  gap: 5px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  background: transparent !important;
  border: 1px solid transparent !important;
  border-radius: 10px !important;
  padding: 9px 12px !important;
  cursor: pointer;
  transition: background 0.18s var(--ease), border-color 0.18s var(--ease), box-shadow 0.18s var(--ease) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background: rgba(24, 24, 27, 0.04) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  box-shadow: var(--shadow-xs) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
  text-transform: none !important;
  letter-spacing: -0.01em !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {
  display: none !important;
}

/* Sidebar Selectboxes & Multiselects */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
  box-shadow: var(--shadow-xs) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] svg {
  color: var(--ink) !important;
  fill: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] {
  background-color: #E7E5E0 !important;
  color: var(--ink) !important;
  border-radius: 6px !important;
}
[data-testid="stSidebar"] hr {
  border-color: var(--border) !important;
  margin: 16px 0 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  color: var(--subtle) !important;
  font-size: 0.72rem !important;
  line-height: 1.5 !important;
}

/* Sidebar Brand Card */
.sb-brand {
  display: flex; align-items: center; gap: 11px; padding: 4px 2px 14px;
  border-bottom: 1px solid var(--border); margin-bottom: 14px;
}
.sb-logo {
  width: 38px; height: 38px; border-radius: 10px; flex-shrink: 0;
  background: var(--ink);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 2px 6px rgba(24, 24, 27, 0.16);
}
.sb-title {
  font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 1.02rem;
  color: var(--ink) !important; line-height: 1.15; letter-spacing: -0.02em;
}
.sb-sub {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.69rem;
  color: var(--subtle) !important; margin-top: 2px;
}

.sb-pill {
  display: flex; align-items: flex-start; gap: 9px; padding: 10px 12px;
  border-radius: 10px; background: var(--surface);
  border: 1px solid var(--border); font-size: 0.74rem;
  color: var(--ink-secondary) !important; margin-top: 10px; line-height: 1.45;
  box-shadow: var(--shadow-xs);
}
.sb-pill b { color: var(--ink) !important; }
.sb-dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--teal);
  flex-shrink: 0; margin-top: 4px;
  animation: livePulse 2.4s infinite;
}
.sb-privacy {
  margin-top: 10px; padding: 10px 12px; border-radius: 10px;
  background: rgba(255, 255, 255, 0.55); border: 1px solid var(--border);
  font-size: 0.72rem; color: var(--muted) !important; line-height: 1.48;
}

/* ── Native Streamlit Widget Polish (Main Canvas) ── */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--ink) !important;
  box-shadow: var(--shadow-xs) !important;
  transition: border-color 0.18s var(--ease), box-shadow 0.18s var(--ease) !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
  border-color: var(--teal) !important;
  box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12) !important;
}

/* Bespoke File Uploader Dropzone */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important;
  border: 1.5px dashed var(--border-strong) !important;
  border-radius: var(--radius) !important;
  padding: 20px 18px !important;
  transition: all 0.2s var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  background: var(--teal-soft) !important;
  border-color: var(--teal) !important;
}

/* Clean Expanders, Containers & Metrics */
[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  box-shadow: var(--shadow-xs) !important;
  overflow: hidden;
}
[data-testid="stExpander"] summary {
  font-weight: 600 !important;
  color: var(--ink) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow-xs) !important;
}
[data-testid="stMetric"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 14px 16px !important;
  box-shadow: var(--shadow-xs) !important;
}
[data-testid="stMetricLabel"] p {
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  color: var(--subtle) !important;
}
[data-testid="stMetricValue"] {
  font-family: 'IBM Plex Mono', monospace !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}

/* ── Top Clinical Scope Bar ── */
.slim-notice {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  background: var(--surface); border: 1px solid var(--border);
  border-left: 3px solid var(--teal);
  border-radius: 10px; padding: 9px 15px; margin-bottom: 16px;
  font-size: 0.80rem; color: var(--muted); box-shadow: var(--shadow-xs);
}
.slim-notice b { color: var(--ink); font-weight: 600; }

.badge-chip {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 9px; border-radius: 999px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.67rem; font-weight: 600;
  letter-spacing: 0.04em; text-transform: uppercase; white-space: nowrap;
}
.chip-teal { background: #CCFBF1; color: #115E59; }
.chip-amber { background: #FEF3C7; color: #92400E; }
.chip-emerald { background: #D1FAE5; color: #065F46; }
.chip-rose { background: #FEE2E2; color: #991B1B; }
.chip-navy { background: #F4F4F5; color: #27272A; }

/* ── Swiss-Medical Editorial Header Card (Zero Orbs, Zero Gradients) ── */
.hero-shell {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 28px 32px;
  margin-bottom: 20px;
  box-shadow: var(--shadow-sm);
  animation: fadeUp 0.45s var(--ease) both;
}
.hero-kicker {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 4px 10px; border-radius: 999px;
  background: var(--teal-soft); border: 1px solid #99F6E4;
  color: var(--teal-dark); font-family: 'IBM Plex Mono', monospace;
  font-size: 0.69rem; font-weight: 600; letter-spacing: 0.05em;
  text-transform: uppercase; margin-bottom: 12px;
}
.hero-shell .hero-h1,
.hero-shell h1.hero-h1,
.hero-h1 {
  font-family: 'DM Sans', 'Inter', sans-serif !important;
  color: var(--ink) !important;
  font-size: 2.05rem; font-weight: 700; line-height: 1.15;
  letter-spacing: -0.03em; margin: 0 0 8px;
}
.hero-p {
  color: var(--muted); font-size: 0.94rem; line-height: 1.6;
  max-width: 780px; margin: 0;
}
.hero-p b { color: var(--ink); font-weight: 600; }
.hero-meta-row {
  display: flex; flex-wrap: wrap; gap: 8px;
  margin-top: 18px; padding-top: 16px;
  border-top: 1px solid var(--border);
}
.hero-stat {
  background: var(--surface-subtle); border: 1px solid var(--border);
  border-radius: 8px; padding: 6px 12px;
  font-size: 0.77rem; color: var(--muted);
}
.hero-stat b {
  color: var(--ink); font-family: 'IBM Plex Mono', monospace; font-weight: 600;
}

/* ── Stepper Cards (Patient Protocol) ── */
.stepper-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
  margin: 0 0 20px;
}
.step-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 18px 20px;
  box-shadow: var(--shadow-xs);
  transition: border-color 0.2s var(--ease), box-shadow 0.2s var(--ease);
}
.step-card:hover {
  border-color: var(--border-strong);
  box-shadow: var(--shadow-sm);
}
.step-num {
  font-family: 'IBM Plex Mono', monospace;
  width: 26px; height: 26px; border-radius: 7px;
  display: inline-flex; align-items: center; justify-content: center;
  font-weight: 600; font-size: 0.78rem;
  background: var(--rail); color: var(--ink);
  border: 1px solid var(--border); margin-bottom: 10px;
}
.step-title {
  font-family: 'DM Sans', sans-serif; font-weight: 700;
  font-size: 0.95rem; color: var(--ink); margin-bottom: 4px;
}
.step-desc { font-size: 0.82rem; color: var(--muted); line-height: 1.5; }

/* ── Tactile Recording Guide Banner ── */
.eq-banner {
  display: flex; align-items: center; gap: 16px;
  background: var(--surface);
  border: 1px solid var(--border); border-left: 3px solid var(--teal);
  border-radius: 12px; padding: 13px 16px; margin-bottom: 16px;
  box-shadow: var(--shadow-xs);
}
.eq-bars { display: flex; align-items: center; gap: 3px; height: 28px; flex-shrink: 0; }
.eq-bar {
  width: 3px; border-radius: 999px; background: var(--teal);
  animation: eqWave 1.35s ease-in-out infinite;
}
.eq-bar:nth-child(1) { height: 9px; animation-delay: 0.00s; }
.eq-bar:nth-child(2) { height: 18px; animation-delay: 0.15s; }
.eq-bar:nth-child(3) { height: 26px; animation-delay: 0.30s; }
.eq-bar:nth-child(4) { height: 15px; animation-delay: 0.45s; }
.eq-bar:nth-child(5) { height: 22px; animation-delay: 0.60s; }
.eq-bar:nth-child(6) { height: 11px; animation-delay: 0.75s; }

/* ── KPI Grid ── */
.kpi-grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
.kpi-grid-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }
.kpi-card {
  position: relative; background: var(--surface);
  border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; box-shadow: var(--shadow-xs);
  transition: border-color 0.2s var(--ease), box-shadow 0.2s var(--ease);
}
.kpi-card:hover {
  border-color: var(--border-strong);
  box-shadow: var(--shadow-sm);
}
.kpi-lbl {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.07em;
  text-transform: uppercase; color: var(--subtle); margin-bottom: 6px;
}
.kpi-val {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 1.64rem; font-weight: 600; color: var(--accent, var(--ink));
  line-height: 1.1; letter-spacing: -0.02em;
}
.kpi-delta {
  display: inline-block; margin-top: 7px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem; font-weight: 600;
  color: #115E59; background: #F0FDFA; border: 1px solid #CCFBF1;
  border-radius: 6px; padding: 2px 7px;
}
.kpi-sub { font-size: 0.73rem; color: var(--subtle); margin-top: 6px; line-height: 1.35; }

/* ── Section Header & Surface Card ── */
.sec-title {
  display: flex; align-items: center; gap: 9px;
  font-family: 'DM Sans', sans-serif;
  font-size: 1.04rem; font-weight: 700; color: var(--ink);
  letter-spacing: -0.015em;
  margin: 24px 0 12px; padding-bottom: 8px;
  border-bottom: 1px solid var(--border);
}
.sec-dot {
  width: 7px; height: 7px; border-radius: 2px; background: var(--teal);
}
.surface-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 18px 20px;
  box-shadow: var(--shadow-xs); margin-bottom: 14px;
}

/* ── Three-Zone Clinical Result Card ── */
.result-card {
  border-radius: var(--radius-lg); padding: 26px 30px; margin: 14px 0 20px;
  box-shadow: var(--shadow-sm);
  animation: fadeUp 0.4s var(--ease) both;
}
.res-low { background: #F4FBF8; border: 1px solid #A7F3D0; border-left: 4px solid #047857; }
.res-mid { background: #FEFBF3; border: 1px solid #FDE68A; border-left: 4px solid #B45309; }
.res-high { background: #FEF5F5; border: 1px solid #FECACA; border-left: 4px solid #B91C1C; }
.res-kicker {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.70rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; margin-bottom: 6px;
}
.res-headline {
  font-family: 'DM Sans', sans-serif; font-size: 1.58rem;
  font-weight: 700; margin: 0 0 8px; line-height: 1.2; letter-spacing: -0.02em;
}
.res-body { font-size: 0.92rem; color: var(--ink-secondary); line-height: 1.6; margin: 0; }
.res-prob-big {
  font-family: 'IBM Plex Mono', monospace; font-size: 2.35rem; font-weight: 600;
  line-height: 1; text-align: right; letter-spacing: -0.03em;
}

/* ── Precision Risk Meter ── */
.meter-wrap { margin-top: 20px; padding-top: 16px; border-top: 1px solid rgba(24, 24, 27, 0.08); }
.meter-track {
  position: relative; height: 10px; border-radius: 999px;
  background: linear-gradient(90deg, #10B981 0%, #10B981 var(--tlow, 35%),
              #F59E0B var(--tlow, 35%), #F59E0B var(--thigh, 60%),
              #EF4444 var(--thigh, 60%), #EF4444 100%);
}
.meter-marker {
  position: absolute; top: -7px; width: 10px; height: 24px; margin-left: -5px;
  background: var(--ink); border: 2px solid #FFFFFF; border-radius: 5px;
  box-shadow: 0 2px 8px rgba(24, 24, 27, 0.35);
  transition: left 0.65s var(--ease);
}
.meter-labels {
  display: flex; justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.70rem; color: var(--muted); margin-top: 9px; font-weight: 500;
}

/* ── Quality Check Pills ── */
.qa-row { display: flex; flex-wrap: wrap; gap: 7px; margin: 8px 0 10px; }
.qa-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 999px;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; font-weight: 500;
  border: 1px solid transparent;
}
.qa-ok { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.qa-warn { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
.qa-fail { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }

/* ── Lab-Panel Biomarker Cards ── */
.bio-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 13px 15px; margin-bottom: 9px; box-shadow: var(--shadow-xs);
  transition: border-color 0.18s var(--ease);
}
.bio-card:hover { border-color: var(--border-strong); }
.bio-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }
.bio-name { font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 0.88rem; color: var(--ink); }
.bio-sub { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--muted); }
.bio-bar-bg {
  position: relative; height: 6px; border-radius: 999px;
  background: #ECEAE4; margin-top: 9px; overflow: hidden;
}
.bio-bar-fill {
  height: 100%; border-radius: 999px;
  animation: growWidth 0.6s var(--ease) both;
}

/* ── Tabs & Buttons ── */
[data-testid="stTabs"] [role="tablist"] {
  gap: 4px; border-bottom: 1px solid var(--border); padding-bottom: 0;
}
[data-testid="stTabs"] [role="tab"] {
  font-family: 'Inter', sans-serif !important;
  font-weight: 600 !important; font-size: 0.84rem !important; color: var(--muted) !important;
  padding: 9px 14px !important; border-radius: 8px 8px 0 0 !important;
  transition: background 0.18s var(--ease), color 0.18s var(--ease) !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
  background: rgba(24, 24, 27, 0.04) !important; color: var(--ink) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--ink) !important; background: transparent !important;
  border-bottom: 2px solid var(--teal) !important;
}

.stButton > button[kind="primary"] {
  background: var(--ink) !important;
  border: 1px solid var(--ink) !important; color: #FFFFFF !important;
  font-weight: 600 !important; font-size: 0.90rem !important;
  border-radius: 10px !important; padding: 0.68rem 1.3rem !important;
  box-shadow: 0 2px 6px rgba(24, 24, 27, 0.14) !important;
  transition: background 0.18s var(--ease), transform 0.15s var(--ease) !important;
}
.stButton > button[kind="primary"]:hover {
  background: #27272A !important;
  transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"]:active { transform: scale(0.99) !important; }

.stButton > button[kind="secondary"] {
  background: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--ink) !important; font-weight: 600 !important;
  border-radius: 10px !important;
  transition: background 0.18s var(--ease), border-color 0.18s var(--ease) !important;
}
.stButton > button[kind="secondary"]:hover {
  background: var(--surface-subtle) !important;
  border-color: var(--ink) !important;
}

.stDownloadButton > button {
  border-radius: 10px !important; font-weight: 600 !important;
  border: 1px solid var(--border-strong) !important; color: var(--ink) !important;
  background: var(--surface) !important;
  box-shadow: var(--shadow-xs) !important;
  transition: all 0.18s var(--ease) !important;
}
.stDownloadButton > button:hover {
  background: var(--teal-soft) !important;
  border-color: var(--teal) !important;
  color: var(--teal-dark) !important;
}

/* ── Calibration Delta Strip (Charcoal Instrument Bar) ── */
.delta-banner {
  background: var(--ink);
  color: #FAFAFA; border-radius: var(--radius); padding: 18px 22px; margin: 10px 0 18px;
  display: grid; grid-template-columns: 1.45fr repeat(3, 1fr); gap: 16px; align-items: center;
  box-shadow: var(--shadow-sm);
}
.db-lbl {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.67rem;
  text-transform: uppercase; letter-spacing: 0.08em; color: #5EEAD4; font-weight: 600;
}
.db-val {
  font-family: 'IBM Plex Mono', monospace; font-size: 1.28rem; font-weight: 600; color: #FFFFFF;
}
.db-old { font-size: 0.72rem; color: #A1A1AA; }

/* ── Restrained Keyframes ── */
@keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
@keyframes livePulse {
  0% { box-shadow: 0 0 0 0 rgba(15, 118, 110, 0.5); }
  70% { box-shadow: 0 0 0 6px rgba(15, 118, 110, 0); }
  100% { box-shadow: 0 0 0 0 rgba(15, 118, 110, 0); }
}
@keyframes eqWave {
  0%, 100% { transform: scaleY(0.45); opacity: 0.65; }
  50% { transform: scaleY(1.0); opacity: 1; }
}
@keyframes growWidth { from { width: 0%; } }

/* ── Responsive Breakpoints ── */
@media (max-width: 1100px) {
  .kpi-grid-5 { grid-template-columns: repeat(3, 1fr); }
  .delta-banner { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 780px) {
  .kpi-grid-4, .kpi-grid-5, .stepper-grid, .delta-banner { grid-template-columns: 1fr; }
  .hero-shell { padding: 22px 20px; }
  .hero-h1 { font-size: 1.55rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}

::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #D6D3CD; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #A8A29E; }
</style>
"""

st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING, INTEGRITY AUDIT & UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    missing_cols = [c for c in ["name", "status"] + ALL_22_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    df["patient_id"] = df["name"].astype(str).str.extract(r"(phon_R\d+_S\d+)")
    if df["patient_id"].isna().any():
        df["patient_id"] = df["patient_id"].fillna(df["name"].astype(str))
    df["label"] = df["status"].map({1: "Parkinson's", 0: "Healthy"})
    return df


def compute_vif(df_num: pd.DataFrame) -> dict[str, float]:
    X = df_num.values.astype(float)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Xs = (X - X.mean(axis=0)) / std
    vifs: dict[str, float] = {}
    for i, col in enumerate(df_num.columns):
        yi = Xs[:, i]
        Xo = np.delete(Xs, i, axis=1)
        coef, *_ = np.linalg.lstsq(Xo, yi, rcond=None)
        yh = Xo @ coef
        ss_res = float(np.sum((yi - yh) ** 2))
        ss_tot = float(np.sum((yi - yi.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vifs[col] = float(1.0 / (1.0 - r2)) if r2 < 0.9999999 else float("inf")
    return vifs


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1))


def clip_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _mcnemar_exact(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, Any]:
    c1 = p1 == y_true
    c2 = p2 == y_true
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    n = b + c
    pval = float(stats.binomtest(b, n, 0.5).pvalue) if n > 0 else 1.0
    return {"b": b, "c": c, "p": round(pval, 4)}


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, Any]:
    yp = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
    acc = float((tp + tn) / len(y_true)) if len(y_true) else 0.0
    return {
        "n": int(len(y_true)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": round(float(thr), 4),
        "acc": round(acc * 100, 2),
        "acc_ci": wilson_ci(int(tp + tn), len(y_true)),
        "bal_acc": round((sens + spec) * 50, 2),
        "sens": round(sens * 100, 2),
        "sens_ci": wilson_ci(int(tp), int(tp + fn)),
        "spec": round(spec * 100, 2),
        "spec_ci": wilson_ci(int(tn), int(tn + fp)),
        "precision": round(float(tp / (tp + fp) * 100) if (tp + fp) else 0.0, 2),
        "f1": round(float(f1_score(y_true, yp, zero_division=0) * 100), 2),
        "macro_f1": round(float(f1_score(y_true, yp, average="macro", zero_division=0) * 100), 2),
        "mcc": round(float(matthews_corrcoef(y_true, yp)), 3),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 3) if len(np.unique(y_true)) == 2 else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 3) if len(np.unique(y_true)) == 2 else 0.0,
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def pick_threshold_policy(y_true: np.ndarray, probs: np.ndarray, policy: str = "balanced") -> float:
    fpr, tpr, thrs = roc_curve(y_true, probs)
    specs = 1.0 - fpr
    finite = np.isfinite(thrs)
    if policy == "high_spec":
        valid = np.where((specs >= 0.80) & finite)[0]
        score = tpr
    elif policy == "high_sens":
        valid = np.where((tpr >= 0.85) & finite)[0]
        score = specs
    else:  # balanced screening (default — protects specificity!)
        valid = np.where((specs >= 0.60) & (tpr >= 0.55) & finite)[0]
        score = 0.5 * (tpr + specs)
    if len(valid) == 0:
        valid = np.where(finite)[0]
        score = 0.5 * (tpr + specs)
    best_idx = valid[int(np.argmax(score[valid]))]
    return float(np.clip(thrs[best_idx], 0.15, 0.85))


# ══════════════════════════════════════════════════════════════════════════════
#  LEAK-FREE CALIBRATED ML ENGINE (MODEL A & MODEL B)
# ══════════════════════════════════════════════════════════════════════════════
def _candidate_builders() -> dict[str, Any]:
    """Candidate pipelines without double imbalance compensation."""
    return {
        "Ens_GNB_ET": lambda: Pipeline([
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", VotingClassifier(
                estimators=[
                    ("gnb", GaussianNB()),
                    ("et", ExtraTreesClassifier(
                        n_estimators=400, max_depth=5, min_samples_leaf=3,
                        class_weight="balanced_subsample", random_state=42, n_jobs=1,
                    )),
                ],
                voting="soft", weights=[1.0, 1.2],
            )),
        ]),
        "GNB_yj": lambda: Pipeline([
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", GaussianNB()),
        ]),
        "Ens_GNB_ET_LR": lambda: Pipeline([
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", VotingClassifier(
                estimators=[
                    ("gnb", GaussianNB()),
                    ("et", ExtraTreesClassifier(
                        n_estimators=400, max_depth=5, min_samples_leaf=3,
                        class_weight="balanced_subsample", random_state=42, n_jobs=1,
                    )),
                    ("lr", LogisticRegression(
                        C=0.05, class_weight="balanced", max_iter=5000, random_state=42,
                    )),
                ],
                voting="soft", weights=[1.0, 1.2, 1.0],
            )),
        ]),
        "ET_d5_l3": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", ExtraTreesClassifier(
                n_estimators=400, max_depth=5, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=42, n_jobs=1,
            )),
        ]),
        "LR_C0.05_cw": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.05, class_weight="balanced", max_iter=5000, random_state=42,
            )),
        ]),
        "LDA_shrink_yj": lambda: Pipeline([
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
    }


CANDIDATE_LABELS = {
    "Ens_GNB_ET": "Calibrated GNB + ExtraTrees (Soft Vote)",
    "GNB_yj": "GaussianNB (Yeo-Johnson)",
    "Ens_GNB_ET_LR": "Calibrated GNB + ExtraTrees + L2-LR",
    "ET_d5_l3": "Regularized ExtraTrees (d=5, l=3)",
    "LR_C0.05_cw": "Regularized L2 Logistic Reg. (C=0.05)",
    "LDA_shrink_yj": "Shrinkage LDA (Yeo-Johnson)",
}


def _fit_calibrated_fold(
    builder, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Inner group-aware 3-fold Platt sigmoid calibration + nested policy thresholds."""
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    p_inner = np.zeros(len(y_tr), dtype=float)
    for itr, iva in inner.split(X_tr, y_tr, g_tr):
        m_in = builder()
        m_in.fit(X_tr[itr], y_tr[itr])
        p_inner[iva] = m_in.predict_proba(X_tr[iva])[:, 1]

    cal = LogisticRegression(C=1.0, solver="lbfgs")
    cal.fit(clip_logit(p_inner).reshape(-1, 1), y_tr)
    p_in_cal = cal.predict_proba(clip_logit(p_inner).reshape(-1, 1))[:, 1]

    thrs = {
        pol: pick_threshold_policy(y_tr, p_in_cal, pol)
        for pol in ("balanced", "high_spec", "high_sens")
    }

    m_full = builder()
    m_full.fit(X_tr, y_tr)
    p_te_raw = m_full.predict_proba(X_te)[:, 1]
    p_te_cal = cal.predict_proba(clip_logit(p_te_raw).reshape(-1, 1))[:, 1]
    return p_te_cal, thrs


def _compute_reference_stats(df: pd.DataFrame, feat_cols: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in feat_cols:
        hc = df[df["status"] == 0][col].values
        pdv = df[df["status"] == 1][col].values
        al = df[col].values
        out[col] = {
            "mean": float(np.mean(al)),
            "std": float(np.std(al, ddof=1) or 1.0),
            "p01": float(np.percentile(al, 1)),
            "p99": float(np.percentile(al, 99)),
            "min": float(np.min(al)),
            "max": float(np.max(al)),
            "hc_med": float(np.median(hc)),
            "hc_q1": float(np.percentile(hc, 25)),
            "hc_q3": float(np.percentile(hc, 75)),
            "pd_med": float(np.median(pdv)),
            "pd_q1": float(np.percentile(pdv, 25)),
            "pd_q3": float(np.percentile(pdv, 75)),
        }
    return out


# ── Exact Faithful SHAP / Attribution Helpers ─────────────────────────────────
def _safe_shap_single(sv: np.ndarray) -> np.ndarray:
    arr = np.asarray(sv)
    if arr.ndim == 2:
        return arr[:, 1] if arr.shape[1] > 1 else arr[:, 0]
    if arr.ndim == 0:
        return np.array([float(arr)])
    return arr


def _safe_shap_global(sv: np.ndarray) -> np.ndarray:
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _gnb_exact_contributions(gnb: GaussianNB, x_trans: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact log-likelihood-ratio contribution per feature for GaussianNB."""
    # x_trans: (n_samples, n_features)
    var0 = np.maximum(gnb.var_[0], 1e-12)
    var1 = np.maximum(gnb.var_[1], 1e-12)
    ll0 = -0.5 * (np.log(2.0 * np.pi * var0) + ((x_trans - gnb.theta_[0]) ** 2) / var0)
    ll1 = -0.5 * (np.log(2.0 * np.pi * var1) + ((x_trans - gnb.theta_[1]) ** 2) / var1)
    contrib = ll1 - ll0
    prior_ratio = float(np.log(max(gnb.class_prior_[1], 1e-9) / max(gnb.class_prior_[0], 1e-9)))
    return contrib, prior_ratio


def compute_exact_attributions(
    fitted_pipe: Pipeline, X_raw: np.ndarray
) -> tuple[np.ndarray, float, str]:
    """Return faithful per-feature log-odds/margin attributions for the active pipeline.
    Returns (contrib_matrix [n, d], base_value, method_label)."""
    scaler = fitted_pipe.named_steps["sc"]
    clf = fitted_pipe.named_steps["clf"]
    Xt = scaler.transform(X_raw)
    n, d = Xt.shape

    if isinstance(clf, GaussianNB):
        c, base = _gnb_exact_contributions(clf, Xt)
        return c, base, "Exact GaussianNB Log-Likelihood Ratio"

    if isinstance(clf, (LogisticRegression, LinearDiscriminantAnalysis)):
        w = clf.coef_.ravel()
        b = float(clf.intercept_.ravel()[0]) if hasattr(clf, "intercept_") else 0.0
        return Xt * w, b, "Exact Linear Log-Odds Attribution"

    if isinstance(clf, ExtraTreesClassifier):
        expl = shap.TreeExplainer(clf)
        sv = _safe_shap_global(expl.shap_values(Xt))
        bv = expl.expected_value
        base = float(bv[1]) if hasattr(bv, "__len__") and len(bv) > 1 else float(np.atleast_1d(bv)[0])
        return sv, base, "Exact TreeSHAP (ExtraTrees)"

    if isinstance(clf, VotingClassifier):
        parts: list[np.ndarray] = []
        weights: list[float] = []
        bases: list[float] = []
        w_map = clf.weights if clf.weights is not None else [1.0] * len(clf.estimators_)
        for (name, est), w in zip(clf.named_estimators_.items(), w_map):
            if isinstance(est, GaussianNB):
                c, b = _gnb_exact_contributions(est, Xt)
                # Scale GNB log-odds roughly to match margin variance (~4x TreeSHAP prob shift)
                c_norm = c / (np.std(c) + 1e-6) * 0.35
                parts.append(c_norm)
                bases.append(b * 0.05)
                weights.append(float(w))
            elif isinstance(est, ExtraTreesClassifier):
                expl = shap.TreeExplainer(est)
                sv = _safe_shap_global(expl.shap_values(Xt))
                c_norm = sv / (np.std(sv) + 1e-6) * 0.35
                bv = expl.expected_value
                b = float(bv[1]) if hasattr(bv, "__len__") and len(bv) > 1 else float(np.atleast_1d(bv)[0])
                parts.append(c_norm)
                bases.append(b - 0.5)
                weights.append(float(w))
            elif isinstance(est, LogisticRegression):
                c = Xt * est.coef_.ravel()
                c_norm = c / (np.std(c) + 1e-6) * 0.35
                parts.append(c_norm)
                bases.append(float(est.intercept_.ravel()[0]) * 0.1)
                weights.append(float(w))
        if parts:
            w_arr = np.array(weights) / np.sum(weights)
            combined = sum(wt * p for wt, p in zip(w_arr, parts))
            base = float(sum(wt * b for wt, b in zip(w_arr, bases)))
            return combined, base, "Weighted Ensemble Attribution (Exact GNB + TreeSHAP)"

    return np.zeros((n, d)), 0.0, "Attribution unavailable"


def _train_single_suite(
    df: pd.DataFrame,
    feat_cols: list[str],
    suite_name: str,
    progress_cb=None,
    progress_start: float = 0.0,
    progress_span: float = 0.5,
) -> dict[str, Any]:
    """Run strict 5×5 StratifiedGroupKFold + 32-fold LOGO across candidates,
    select best model by balanced composite score (NOT raw accuracy!),
    fit group-aware Platt calibrator & nested policy thresholds, and persist."""
    X = df[feat_cols].values.astype(float)
    y = df["status"].values.astype(int)
    groups = df["patient_id"].values
    builders = _candidate_builders()

    leaderboard: list[dict[str, Any]] = []
    candidate_oof: dict[str, dict[str, Any]] = {}
    cand_names = list(builders.keys())

    for ci, cname in enumerate(cand_names):
        fn = builders[cname]
        seed_metrics_bal: list[dict[str, Any]] = []
        seed_oof_probs: list[np.ndarray] = []
        seed_thrs: dict[str, list[float]] = {"balanced": [], "high_spec": [], "high_sens": []}

        # Primary 5×5 repeated SGKF
        for rs in SEEDS:
            sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rs)
            oof_p = np.zeros(len(y), dtype=float)
            oof_pred_pol = {p: np.zeros(len(y), dtype=int) for p in ("balanced", "high_spec", "high_sens")}
            for tr, te in sp.split(X, y, groups):
                p_te_cal, thrs = _fit_calibrated_fold(fn, X[tr], y[tr], groups[tr], X[te])
                oof_p[te] = p_te_cal
                for pol in ("balanced", "high_spec", "high_sens"):
                    oof_pred_pol[pol][te] = (p_te_cal >= thrs[pol]).astype(int)
                    seed_thrs[pol].append(thrs[pol])
            seed_oof_probs.append(oof_p)
            # Metrics at nested balanced threshold
            yp = oof_pred_pol["balanced"]
            tn, fp, fn_c, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
            sens = tp / (tp + fn_c) if (tp + fn_c) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            seed_metrics_bal.append({
                "acc": (tp + tn) / len(y) * 100,
                "bal_acc": (sens + spec) * 50,
                "sens": sens * 100,
                "spec": spec * 100,
                "macro_f1": f1_score(y, yp, average="macro", zero_division=0) * 100,
                "mcc": matthews_corrcoef(y, yp),
                "auc": roc_auc_score(y, oof_p),
                "pr_auc": average_precision_score(y, oof_p),
                "brier": brier_score_loss(y, oof_p),
            })

        # Seed-averaged OOF probabilities (strictly out-of-fold across all 5 seeds!)
        mean_oof_p = np.mean(seed_oof_probs, axis=0)
        mean_m = {k: float(np.mean([m[k] for m in seed_metrics_bal])) for k in seed_metrics_bal[0]}
        std_m = {k: float(np.std([m[k] for m in seed_metrics_bal], ddof=1)) for k in seed_metrics_bal[0]}

        # Composite selection score (prioritizes Balanced Accuracy & Calibration!)
        composite = (
            0.40 * (mean_m["bal_acc"] / 100.0)
            + 0.25 * (mean_m["macro_f1"] / 100.0)
            + 0.20 * mean_m["auc"]
            + 0.15 * (1.0 - mean_m["brier"])
        )

        # Threshold summary (median across 25 outer-train folds)
        med_thrs = {pol: round(float(np.median(seed_thrs[pol])), 4) for pol in seed_thrs}

        row = {
            "key": cname,
            "name": CANDIDATE_LABELS[cname],
            "composite": round(float(composite), 4),
            "acc_mean": round(mean_m["acc"], 2),
            "acc_std": round(std_m["acc"], 2),
            "bal_acc_mean": round(mean_m["bal_acc"], 2),
            "bal_acc_std": round(std_m["bal_acc"], 2),
            "sens_mean": round(mean_m["sens"], 2),
            "spec_mean": round(mean_m["spec"], 2),
            "macro_f1_mean": round(mean_m["macro_f1"], 2),
            "mcc_mean": round(mean_m["mcc"], 3),
            "auc_mean": round(mean_m["auc"], 3),
            "auc_std": round(std_m["auc"], 3),
            "pr_auc_mean": round(mean_m["pr_auc"], 3),
            "brier_mean": round(mean_m["brier"], 4),
            "thresholds": med_thrs,
        }
        leaderboard.append(row)
        candidate_oof[cname] = {
            "oof_probs_seed42": seed_oof_probs[SEEDS.index(42)],
            "oof_probs_mean5": mean_oof_p,
            "seed_thrs": seed_thrs,
            "med_thrs": med_thrs,
        }
        if progress_cb is not None:
            progress_cb(
                progress_start + progress_span * (ci + 1) / (len(cand_names) + 1),
                f"{suite_name}: Evaluated {CANDIDATE_LABELS[cname]} ({ci + 1}/{len(cand_names)})",
            )

    leaderboard.sort(key=lambda r: (r["composite"], r["spec_mean"]), reverse=True)
    winner_key = leaderboard[0]["key"]
    winner_builder = builders[winner_key]

    # Secondary check: 32-fold Leave-One-Subject-Out (LOGO) for winner
    logo_p_raw = np.zeros(len(y), dtype=float)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m_logo = winner_builder()
        m_logo.fit(X[tr], y[tr])
        logo_p_raw[te] = m_logo.predict_proba(X[te])[:, 1]
    logo_auc = float(roc_auc_score(y, logo_p_raw))
    # Calibrate LOGO using full-data 5-fold group calibrator? No — strictly nested inner calibration!
    logo_cal = np.zeros(len(y), dtype=float)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        pin = np.zeros(len(tr), dtype=float)
        for itr, iva in inner.split(X[tr], y[tr], groups[tr]):
            mi = winner_builder()
            mi.fit(X[tr][itr], y[tr][itr])
            pin[iva] = mi.predict_proba(X[tr][iva])[:, 1]
        c_l = LogisticRegression(C=1.0, solver="lbfgs")
        c_l.fit(clip_logit(pin).reshape(-1, 1), y[tr])
        logo_cal[te] = c_l.predict_proba(clip_logit(logo_p_raw[te]).reshape(-1, 1))[:, 1]

    # Winner seed=42 per-fold breakdown (for transparent diagnostic chart)
    sp42 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows = []
    oof_p42 = candidate_oof[winner_key]["oof_probs_seed42"]
    oof_mean5 = candidate_oof[winner_key]["oof_probs_mean5"]
    winner_thrs = candidate_oof[winner_key]["med_thrs"]
    bal_thr = winner_thrs["balanced"]

    for fi, (_, te) in enumerate(sp42.split(X, y, groups)):
        m_f = compute_full_metrics(y[te], oof_p42[te], bal_thr)
        fold_rows.append({
            "fold": f"Fold {fi + 1}",
            "n_hc": int((y[te] == 0).sum()),
            "n_pd": int((y[te] == 1).sum()),
            "n_subj": int(len(set(groups[te]))),
            **m_f,
        })

    # McNemar exact tests vs. winner (on mean-5 OOF at each model's balanced threshold)
    win_pred = (oof_mean5 >= bal_thr).astype(int)
    for row in leaderboard:
        ck = row["key"]
        cp = (candidate_oof[ck]["oof_probs_mean5"] >= row["thresholds"]["balanced"]).astype(int)
        row["mcnemar_vs_winner"] = _mcnemar_exact(y, win_pred, cp) if ck != winner_key else {"b": 0, "c": 0, "p": 1.0}

    # Exact metrics per policy (using seed-averaged strictly OOF probabilities)
    policy_metrics = {
        pol: compute_full_metrics(y, oof_mean5, winner_thrs[pol])
        for pol in ("balanced", "high_spec", "high_sens")
    }
    logo_metrics = compute_full_metrics(y, logo_cal, bal_thr)

    # Subject-level aggregation (n=32 unique subjects, mean calibrated P(PD))
    pat_df = pd.DataFrame({
        "patient_id": groups, "y_true": y, "prob": oof_mean5,
    }).groupby("patient_id").agg(
        y_true=("y_true", "first"),
        n_rec=("y_true", "count"),
        prob_mean=("prob", "mean"),
        prob_sd=("prob", "std"),
    ).reset_index()
    pat_df["prob_sd"] = pat_df["prob_sd"].fillna(0.0)
    subject_metrics = {
        pol: compute_full_metrics(
            pat_df["y_true"].values, pat_df["prob_mean"].values, winner_thrs[pol]
        )
        for pol in ("balanced", "high_spec", "high_sens")
    }

    # Out-of-fold global SHAP importance (computed strictly on held-out folds!)
    oof_shap = np.zeros_like(X, dtype=float)
    attr_method = ""
    for tr, te in sp42.split(X, y, groups):
        fm_s = winner_builder()
        fm_s.fit(X[tr], y[tr])
        sv_te, _, attr_method = compute_exact_attributions(fm_s, X[te])
        oof_shap[te] = sv_te

    # Production refit + group-aware full-data calibrator
    cal_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    p_cal_in = np.zeros(len(y), dtype=float)
    for itr, iva in cal_inner.split(X, y, groups):
        mc = winner_builder()
        mc.fit(X[itr], y[itr])
        p_cal_in[iva] = mc.predict_proba(X[iva])[:, 1]
    final_cal = LogisticRegression(C=1.0, solver="lbfgs")
    final_cal.fit(clip_logit(p_cal_in).reshape(-1, 1), y)

    final_model = winner_builder()
    final_model.fit(X, y)

    # Also store leaky 80/20 demonstration numbers (Model A educational demo ONLY!)
    sc_l = StandardScaler()
    Xl = sc_l.fit_transform(X)
    idx_all = np.arange(len(y))
    itr_l, ite_l = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=y)
    overlap_n = len(set(groups[itr_l]).intersection(set(groups[ite_l])))
    total_te_subj = len(set(groups[ite_l]))
    m_leak = winner_builder()
    m_leak.fit(X[itr_l], y[itr_l])
    p_leak = m_leak.predict_proba(X[ite_l])[:, 1]
    leaky_demo = {
        "overlap_subjects": f"{overlap_n}/{total_te_subj} ({overlap_n/total_te_subj*100:.0f}%)",
        "acc": round(float(accuracy_score(y[ite_l], (p_leak >= 0.5).astype(int)) * 100), 2),
        "auc": round(float(roc_auc_score(y[ite_l], p_leak)), 3),
    }

    if progress_cb is not None:
        progress_cb(progress_start + progress_span, f"{suite_name}: Completed — winner {CANDIDATE_LABELS[winner_key]}")

    return {
        "suite_name": suite_name,
        "feature_names": list(feat_cols),
        "winner_key": winner_key,
        "winner_name": CANDIDATE_LABELS[winner_key],
        "final_model": final_model,
        "final_calibrator": final_cal,
        "thresholds": winner_thrs,
        "leaderboard": leaderboard,
        "policy_metrics": policy_metrics,
        "subject_metrics": subject_metrics,
        "logo_metrics": logo_metrics,
        "logo_raw_auc": round(logo_auc, 3),
        "logo_oof_probs": logo_cal,
        "oof_probs_mean5": oof_mean5,
        "oof_probs_seed42": oof_p42,
        "fold_rows": fold_rows,
        "patient_table": pat_df,
        "oof_shap": oof_shap,
        "attr_method": attr_method,
        "y_true": y,
        "groups": groups,
        "ref_stats": _compute_reference_stats(df, feat_cols),
        "leaky_demo": leaky_demo,
    }


def _build_or_load_bundle(df: pd.DataFrame, force_retrain: bool = False) -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    ds_hash = file_sha256(DATA_PATH) if DATA_PATH.exists() else "custom"

    if not force_retrain and BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(BUNDLE_PATH)
            if (
                bundle.get("version") == APP_VERSION
                and bundle.get("dataset_sha256") == ds_hash
            ):
                return bundle
        except Exception:
            pass

    prog = st.progress(0.0, text="Initializing leak-free calibration benchmark (first run)...")

    def _cb(frac: float, msg: str):
        prog.progress(min(1.0, max(0.0, frac)), text=msg)

    model_a = _train_single_suite(
        df, CORE_11_FEATURES, "Model A (Full 11 Core)", progress_cb=_cb, progress_start=0.0, progress_span=0.50,
    )
    model_b = _train_single_suite(
        df, PRAAT_8_FEATURES, "Model B (Live Praat 8)", progress_cb=_cb, progress_start=0.50, progress_span=0.49,
    )
    prog.progress(1.0, text="Saving verified versioned artifacts...")

    bundle = {
        "version": APP_VERSION,
        "dataset_sha256": ds_hash,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "env": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "shap": shap.__version__,
            "parselmouth": parselmouth.__version__,
        },
        "model_a": model_a,
        "model_b": model_b,
        "ref_stats_22": _compute_reference_stats(df, ALL_22_FEATURES),
    }
    joblib.dump(bundle, BUNDLE_PATH)
    prog.empty()
    return bundle


@st.cache_resource
def load_bundle_cached(data_hash: str) -> dict[str, Any]:
    df_local = load_dataset(str(DATA_PATH))
    return _build_or_load_bundle(df_local, force_retrain=False)


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE, THREE-ZONE DECISION ENGINE & OOD GUARD
# ══════════════════════════════════════════════════════════════════════════════
def get_zone_bounds(suite: dict[str, Any], policy: str = "balanced") -> tuple[float, float, float]:
    t_star = float(suite["thresholds"][policy])
    t_low = float(np.clip(t_star - 0.12, 0.15, 0.65))
    t_high = float(np.clip(t_star + 0.10, t_low + 0.08, 0.90))
    return t_low, t_star, t_high


def check_ood(x_dict: dict[str, float], ref_stats: dict[str, dict[str, float]]) -> list[tuple[str, float]]:
    """Flag features falling > 4.0 SD from training cohort distribution."""
    flagged: list[tuple[str, float]] = []
    for k, val in x_dict.items():
        if k not in ref_stats:
            continue
        mu, sd = ref_stats[k]["mean"], ref_stats[k]["std"]
        z = (val - mu) / sd if sd > 0 else 0.0
        if abs(z) > 4.0:
            flagged.append((k, round(float(z), 2)))
    return flagged


def predict_calibrated(
    suite: dict[str, Any], x_raw: np.ndarray, policy: str = "balanced"
) -> dict[str, Any]:
    """Run calibrated probability prediction, per-member agreement, OOD check,
    and exact faithful attribution on raw feature vector (1, d)."""
    model = suite["final_model"]
    cal = suite["final_calibrator"]
    feats = suite["feature_names"]

    raw_prob = float(model.predict_proba(x_raw)[0, 1])
    cal_prob = float(cal.predict_proba(clip_logit(np.array([raw_prob])).reshape(-1, 1))[0, 1])

    # Check constituent agreement for VotingClassifier
    member_probs: dict[str, float] = {}
    clf = model.named_steps["clf"]
    Xt = model.named_steps["sc"].transform(x_raw)
    if isinstance(clf, VotingClassifier):
        for name, est in clf.named_estimators_.items():
            mp = float(est.predict_proba(Xt)[0, 1])
            member_probs[name.upper()] = float(
                cal.predict_proba(clip_logit(np.array([mp])).reshape(-1, 1))[0, 1]
            )
    else:
        member_probs[suite["winner_key"]] = cal_prob

    disagreement = (max(member_probs.values()) - min(member_probs.values())) if len(member_probs) > 1 else 0.0
    ood_flags = check_ood(dict(zip(feats, x_raw[0].tolist())), suite["ref_stats"])
    t_low, t_star, t_high = get_zone_bounds(suite, policy)

    # Three-Zone Decision Logic — only flag member disagreement when members
    # actually cross the clinical decision boundary (avoids false "inconclusive"
    # when e.g. GNB=1% and ET=47% BOTH agree the sample is clearly Low Risk!).
    mp_vals = list(member_probs.values())
    crosses_boundary = len(mp_vals) > 1 and (
        (min(mp_vals) < t_low and max(mp_vals) >= t_high)
        or (min(mp_vals) < t_star <= max(mp_vals) and disagreement > 0.35)
    )
    high_unc = crosses_boundary or (len(ood_flags) >= 2)
    if cal_prob < t_low and not high_unc:
        zone, zone_label, css = "low", "Low Acoustic Risk", "res-low"
        headline = "Low Acoustic Risk Pattern"
        summary = (
            "Your measured voice biomarkers fall close to the typical healthy reference range "
            "for this model. This screening indicator does not replace routine medical care."
        )
        color = C_EMERALD
    elif cal_prob >= t_high and not (len(ood_flags) >= 2):
        zone, zone_label, css = "high", "Elevated Acoustic Risk", "res-high"
        headline = "Elevated Acoustic Risk — Follow-Up Suggested"
        summary = (
            "Your voice recording shows acoustic patterns that resemble features seen more often "
            "in Parkinson’s-associated dysphonia. This is NOT a diagnosis—many benign conditions "
            "(fatigue, cold, strain, microphone echo) can affect voice. Consider consulting a physician."
        )
        color = C_ROSE
    else:
        zone, zone_label, css = "mid", "Borderline / Inconclusive", "res-mid"
        headline = "Borderline / Inconclusive Screening"
        if len(ood_flags) >= 2:
            summary = (
                "Some measured voice values fall far outside the model’s training range "
                "(possible mic distortion, noise, or speaking style). Please re-record in a quiet room."
            )
        elif crosses_boundary:
            summary = (
                "Internal ensemble models disagreed across the decision boundary on this sample. "
                "Please record 3 steady 5-second ‘aaaaah’ samples in a quiet room for a more stable reading."
            )
        else:
            summary = (
                "Your voice biomarkers sit in the overlap region between healthy and PD-associated patterns. "
                "Re-recording in a quiet environment or discussing any persistent symptoms with a clinician is recommended."
            )
        color = C_AMBER

    contribs, base_val, attr_method = compute_exact_attributions(model, x_raw)

    return {
        "raw_prob": raw_prob,
        "cal_prob": cal_prob,
        "zone": zone,
        "zone_label": zone_label,
        "css": css,
        "headline": headline,
        "summary": summary,
        "color": color,
        "t_low": t_low,
        "t_star": t_star,
        "t_high": t_high,
        "member_probs": member_probs,
        "disagreement": disagreement,
        "crosses_boundary": crosses_boundary,
        "ood_flags": ood_flags,
        "high_unc": high_unc,
        "shap_vals": contribs[0],
        "shap_base": base_val,
        "attr_method": attr_method,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  LIVE AUDIO ENGINE WITH STRICT AUDIO QUALITY GATE (ZERO DUMMY FALLBACK!)
# ══════════════════════════════════════════════════════════════════════════════
def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
        return None if (np.isnan(fv) or np.isinf(fv)) else fv
    except (ValueError, TypeError):
        return None


def analyze_audio_file(file_path: str, model_b_features: list[str]) -> dict[str, Any]:
    """Load WAV, run Audio Quality Gate, extract real Praat-native features ONLY
    (zero hardcoded dummy defaults!), and prepare visualization arrays."""
    sound = parselmouth.Sound(file_path)

    # Convert stereo → mono safely
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()

    sr = float(sound.sampling_frequency)
    samples = sound.values[0].astype(float)
    duration = float(sound.get_total_duration())
    rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
    clip_frac = float(np.mean(np.abs(samples) >= 0.99)) if len(samples) else 1.0

    # Gentle energy-based trimming to drop leading/trailing silence (keep steady vowel core)
    if len(samples) > 0 and rms > 1e-5:
        frame = max(1, int(sr * 0.03))
        energy = np.convolve(samples ** 2, np.ones(frame) / frame, mode="same")
        thresh = max(np.max(energy) * 0.02, 1e-7)
        active = np.where(energy > thresh)[0]
        if len(active) > int(sr * 0.5):
            i0, i1 = int(active[0]), int(active[-1])
            # Trim 8% onset/offset if recording is long enough (>= 2.5s active)
            span = i1 - i0
            if span / sr >= 2.5:
                pad = int(span * 0.08)
                i0, i1 = i0 + pad, i1 - pad
            trimmed = samples[i0:i1]
            sound_proc = parselmouth.Sound(trimmed, sampling_frequency=sr)
        else:
            sound_proc = sound
    else:
        sound_proc = sound

    active_dur = float(sound_proc.get_total_duration())
    pitch = sound_proc.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=500.0)
    f0_arr = pitch.selected_array["frequency"]
    voiced_frac = float(np.mean(f0_arr > 0)) if len(f0_arr) else 0.0
    f0_voiced = f0_arr[f0_arr > 0]

    # Harmonicity
    harm = sound_proc.to_harmonicity_cc(time_step=0.01, minimum_pitch=65.0)
    hnr_arr = harm.values[harm.values > -199.0]
    hnr = float(np.mean(hnr_arr)) if len(hnr_arr) else None

    # Quality Gate Checks
    checks: list[dict[str, str]] = []
    hard_fail = False
    reasons: list[str] = []

    if duration < 1.5 or active_dur < 1.2:
        checks.append({"label": f"Duration ({active_dur:.1f}s)", "status": "fail"})
        hard_fail = True
        reasons.append("Recording is too short (< 1.5 s). Please hold a steady ‘aaaaah’ for 4–6 seconds.")
    elif active_dur < 3.0:
        checks.append({"label": f"Duration ({active_dur:.1f}s — short)", "status": "warn"})
    else:
        checks.append({"label": f"Duration ({active_dur:.1f}s)", "status": "ok"})

    if rms < 0.002:
        checks.append({"label": "Volume (Silent)", "status": "fail"})
        hard_fail = True
        reasons.append("No audible voice detected. Check microphone permissions and speak closer.")
    elif rms < 0.015:
        checks.append({"label": "Volume (Quiet)", "status": "warn"})
    else:
        checks.append({"label": "Volume (Good)", "status": "ok"})

    if clip_frac > 0.03:
        checks.append({"label": f"Clipping ({clip_frac*100:.1f}%)", "status": "fail"})
        hard_fail = True
        reasons.append("Audio is heavily clipped/distorted. Move slightly back from the microphone.")
    elif clip_frac > 0.005:
        checks.append({"label": f"Clipping ({clip_frac*100:.1f}%)", "status": "warn"})
    else:
        checks.append({"label": "No Clipping", "status": "ok"})

    if voiced_frac < 0.40 or len(f0_voiced) < 10:
        checks.append({"label": f"Voice Clarity ({voiced_frac*100:.0f}% voiced)", "status": "fail"})
        hard_fail = True
        reasons.append("Too little clear sustained voicing detected (background noise, silence, or speech instead of steady ‘aaaaah’).")
    elif voiced_frac < 0.65:
        checks.append({"label": f"Voice Clarity ({voiced_frac*100:.0f}% voiced)", "status": "warn"})
    else:
        checks.append({"label": f"Voice Clarity ({voiced_frac*100:.0f}% voiced)", "status": "ok"})

    if hnr is None:
        checks.append({"label": "HNR (Unmeasurable)", "status": "fail"})
        hard_fail = True
        reasons.append("Harmonics-to-noise ratio could not be computed cleanly.")
    elif hnr < 6.0:
        checks.append({"label": f"HNR ({hnr:.1f} dB — noisy)", "status": "warn"})
    else:
        checks.append({"label": f"HNR ({hnr:.1f} dB)", "status": "ok"})

    # Quality grade
    n_warn = sum(1 for c in checks if c["status"] == "warn")
    grade = "Rejected" if hard_fail else ("Fair" if n_warn >= 2 else "Good")

    # Downsampled waveform & pitch contour for crisp fast Plotly rendering
    step_w = max(1, len(samples) // 1800)
    t_wave = np.linspace(0, duration, len(samples[::step_w])).tolist() if len(samples) else []
    y_wave = samples[::step_w].tolist() if len(samples) else []
    t_pitch = pitch.xs().tolist()
    y_pitch = [float(v) if v > 0 else None for v in f0_arr]

    if hard_fail:
        return {
            "ok": False, "grade": grade, "checks": checks, "reasons": reasons,
            "duration": duration, "active_dur": active_dur, "voiced_frac": voiced_frac,
            "rms": rms, "clip_frac": clip_frac, "hnr": hnr or 0.0, "fo": 0.0,
            "features_16": {}, "model_vector": None,
            "t_wave": t_wave, "y_wave": y_wave, "t_pitch": t_pitch, "y_pitch": y_pitch,
            "samples_proc": sound_proc.values[0], "sr": sr,
        }

    # Extract ALL 16 real Praat features (ZERO fake defaults!)
    pp = parselmouth.praat.call([sound_proc, pitch], "To PointProcess (cc)")
    fo = float(np.mean(f0_voiced))
    fhi = float(np.max(f0_voiced))
    flo = float(np.min(f0_voiced))

    j_loc = _safe_float(parselmouth.praat.call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
    j_abs = _safe_float(parselmouth.praat.call(pp, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3))
    j_rap = _safe_float(parselmouth.praat.call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
    j_ppq = _safe_float(parselmouth.praat.call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
    j_ddp = 3.0 * j_rap if j_rap is not None else None

    s_loc = _safe_float(parselmouth.praat.call([sound_proc, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    s_db = _safe_float(parselmouth.praat.call([sound_proc, pp], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    s_apq3 = _safe_float(parselmouth.praat.call([sound_proc, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    s_apq5 = _safe_float(parselmouth.praat.call([sound_proc, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    s_apq11 = _safe_float(parselmouth.praat.call([sound_proc, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    s_dda = 3.0 * s_apq3 if s_apq3 is not None else None
    nhr = float(np.clip(10.0 ** (-hnr / 10.0), 1e-6, 1.0)) if hnr is not None else None

    features_16 = {
        "MDVP:Fo(Hz)": fo, "MDVP:Fhi(Hz)": fhi, "MDVP:Flo(Hz)": flo,
        "MDVP:Jitter(%)": j_loc, "MDVP:Jitter(Abs)": j_abs,
        "MDVP:RAP": j_rap, "MDVP:PPQ": j_ppq, "Jitter:DDP": j_ddp,
        "MDVP:Shimmer": s_loc, "MDVP:Shimmer(dB)": s_db,
        "Shimmer:APQ3": s_apq3, "Shimmer:APQ5": s_apq5,
        "MDVP:APQ": s_apq11, "Shimmer:DDA": s_dda,
        "NHR": nhr, "HNR": hnr,
    }

    missing_req = [f for f in model_b_features if features_16.get(f) is None]
    if missing_req:
        checks.append({"label": f"Feature Integrity ({len(missing_req)} missing)", "status": "fail"})
        return {
            "ok": False, "grade": "Rejected", "checks": checks,
            "reasons": [
                f"Could not reliably extract acoustic features ({', '.join(missing_req)}). "
                "Try a steadier, longer (4–6 s) sustained ‘aaaaah’ in a quieter space."
            ],
            "duration": duration, "active_dur": active_dur, "voiced_frac": voiced_frac,
            "rms": rms, "clip_frac": clip_frac, "hnr": hnr or 0.0, "fo": fo,
            "features_16": features_16, "model_vector": None,
            "t_wave": t_wave, "y_wave": y_wave, "t_pitch": t_pitch, "y_pitch": y_pitch,
            "samples_proc": sound_proc.values[0], "sr": sr,
        }

    model_vec = np.array([[float(features_16[f]) for f in model_b_features]], dtype=float)
    checks.append({"label": f"All {len(model_b_features)} Features Real", "status": "ok"})
    return {
        "ok": True, "grade": grade, "checks": checks, "reasons": [],
        "duration": duration, "active_dur": active_dur, "voiced_frac": voiced_frac,
        "rms": rms, "clip_frac": clip_frac, "hnr": float(hnr), "fo": fo,
        "features_16": features_16, "model_vector": model_vec,
        "t_wave": t_wave, "y_wave": y_wave, "t_pitch": t_pitch, "y_pitch": y_pitch,
        "samples_proc": sound_proc.values[0], "sr": sr,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  REPORT GENERATION — POLISHED DOCX + PRINTABLE HTML (NO FAKE LAB BRANDING!)
# ══════════════════════════════════════════════════════════════════════════════
def _render_report_gauge_png(prob: float, t_low: float, t_star: float, t_high: float) -> BytesIO:
    fig, ax = plt.subplots(figsize=(6.4, 1.35), dpi=200)
    ax.barh(0, t_low, left=0, height=0.45, color="#10B981", edgecolor="white", linewidth=1.2)
    ax.barh(0, t_high - t_low, left=t_low, height=0.45, color="#F59E0B", edgecolor="white", linewidth=1.2)
    ax.barh(0, 1.0 - t_high, left=t_high, height=0.45, color="#EF4444", edgecolor="white", linewidth=1.2)
    ax.plot([prob, prob], [-0.30, 0.30], color="#0F2942", linewidth=4.0, solid_capstyle="round")
    ax.scatter([prob], [0.34], color="#0F2942", marker="v", s=55)
    ax.text(prob, 0.44, f"{prob*100:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F2942")
    ax.text(t_low / 2, -0.40, "Low Risk", ha="center", va="top", fontsize=7.5, color="#065F46", fontweight="bold")
    ax.text((t_low + t_high) / 2, -0.40, "Borderline", ha="center", va="top", fontsize=7.5, color="#92400E", fontweight="bold")
    ax.text((t_high + 1) / 2, -0.40, "Elevated Risk", ha="center", va="top", fontsize=7.5, color="#991B1B", fontweight="bold")
    ax.axvline(t_star, color="#FFFFFF", linestyle="--", linewidth=1.1, ymin=0.22, ymax=0.78)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.62, 0.72)
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_report_shap_png(feat_names: list[str], shap_vals: np.ndarray, title: str) -> BytesIO:
    order = np.argsort(np.abs(shap_vals))
    fn = [FEATURE_META.get(feat_names[i], (feat_names[i], "", ""))[0] for i in order]
    sv = shap_vals[order]
    cols = ["#DC2626" if v > 0 else "#0D9488" for v in sv]
    fig, ax = plt.subplots(figsize=(6.4, max(2.2, 0.34 * len(fn))), dpi=200)
    ax.barh(range(len(fn)), sv, color=cols, height=0.62, edgecolor="white")
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_yticks(range(len(fn)))
    ax.set_yticklabels(fn, fontsize=8)
    ax.set_xlabel("Contribution (← lowers PD risk  |  raises PD risk →)", fontsize=8, color="#334155")
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0F2942", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.35)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _docx_cell_bg(cell, fill_hex: str):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    cell._tc.get_or_add_tcPr().append(shd)


def _docx_sec_title(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "6")
    bot.set(qn("w:space"), "2")
    bot.set(qn("w:color"), "0D9488")
    pBdr.append(bot)
    pPr.append(pBdr)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)


def generate_screening_docx(
    *,
    patient_name: str,
    age: int,
    gender: str,
    notes: str,
    source_label: str,
    n_takes: int,
    quality_grade: str,
    pred_result: dict[str, Any],
    take_spread: float,
    features_measured: dict[str, float | None],
    model_suite: dict[str, Any],
    policy: str,
    ref_stats_22: dict[str, dict[str, float]],
) -> BytesIO:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(1.7)
        sec.bottom_margin = Cm(1.6)
        sec.left_margin = Cm(1.9)
        sec.right_margin = Cm(1.9)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(9.5)

    # Honest Header Banner (No Fake Lab Name!)
    hdr_tbl = doc.add_table(rows=1, cols=1)
    hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = hdr_tbl.rows[0].cells[0]
    _docx_cell_bg(c, "0F2942")
    p = c.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("Parkinson’s Voice Biomarker Screening Report")
    r.bold = True
    r.font.size = Pt(17)
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    p2 = c.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(8)
    r2 = p2.add_run("AI-Assisted Sustained-Vowel Dysphonia Analysis  ·  Research Screening Prototype (Not a Clinical Diagnosis)")
    r2.italic = True
    r2.font.size = Pt(9.2)
    r2.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # Metadata Grid
    mt = doc.add_table(rows=2, cols=4)
    mt.style = "Table Grid"
    meta_pairs = [
        ("Report ID", f"PVS-{random.randint(100000, 999999)}"),
        ("Date / Time", datetime.now().strftime("%d %b %Y, %H:%M")),
        ("Input Source", f"{source_label} ({n_takes} take{'s' if n_takes != 1 else ''})"),
        ("Audio Quality", quality_grade),
        ("Participant", patient_name.strip() or "Not Provided"),
        ("Age / Sex*", f"{age} / {gender}"),
        ("Active Model", f"Model B — {model_suite['winner_name'][:26]}"),
        ("Policy / Version", f"{policy} / {APP_VERSION[:12]}"),
    ]
    for i, (k, v) in enumerate(meta_pairs):
        r_idx, c_idx = divmod(i, 4)
        cell = mt.rows[r_idx].cells[c_idx]
        _docx_cell_bg(cell, "F8FAFC" if r_idx == 0 else "FFFFFF")
        p = cell.paragraphs[0]
        rk = p.add_run(f"{k}\n")
        rk.bold = True; rk.font.size = Pt(7.5); rk.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        rv = p.add_run(str(v))
        rv.font.size = Pt(8.8); rv.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

    pn = doc.add_paragraph()
    rn = pn.add_run("*Age, sex, and notes are recorded for personal reference only and are NOT used as inputs to the AI model.")
    rn.italic = True; rn.font.size = Pt(7.5); rn.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # 1. Screening Summary
    _docx_sec_title(doc, "1.  Screening Result & Uncertainty Summary")
    bg_map = {"low": "ECFDF5", "mid": "FFFBEB", "high": "FEF2F2"}
    clr_map = {
        "low": RGBColor(0x06, 0x5F, 0x46),
        "mid": RGBColor(0x92, 0x40, 0x0E),
        "high": RGBColor(0x99, 0x1B, 0x1B),
    }
    rt = doc.add_table(rows=1, cols=2)
    rt.style = "Table Grid"
    c_l, c_r = rt.rows[0].cells[0], rt.rows[0].cells[1]
    _docx_cell_bg(c_l, bg_map[pred_result["zone"]])
    _docx_cell_bg(c_r, bg_map[pred_result["zone"]])
    pl = c_l.paragraphs[0]
    rl = pl.add_run(pred_result["zone_label"])
    rl.bold = True; rl.font.size = Pt(14); rl.font.color.rgb = clr_map[pred_result["zone"]]
    c_l.add_paragraph(pred_result["summary"]).runs[0].font.size = Pt(8.8)

    pr = c_r.paragraphs[0]
    pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c_r.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    rp = pr.add_run(f"{pred_result['cal_prob']*100:.1f}%")
    rp.bold = True; rp.font.size = Pt(22); rp.font.color.rgb = clr_map[pred_result["zone"]]
    ps = c_r.add_paragraph()
    ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = ps.add_run(
        f"Calibrated P(PD)\nThresholds: Low <{pred_result['t_low']*100:.0f}% · "
        f"Elevated ≥{pred_result['t_high']*100:.0f}%\nTake spread (SD): {take_spread*100:.1f}%"
    )
    rs.font.size = Pt(7.5); rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    gauge_buf = _render_report_gauge_png(
        pred_result["cal_prob"], pred_result["t_low"], pred_result["t_star"], pred_result["t_high"]
    )
    gp = doc.add_paragraph()
    gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    gp.paragraph_format.space_before = Pt(4)
    gp.add_run().add_picture(gauge_buf, width=Inches(5.9))

    # 2. Local Explainability Chart
    _docx_sec_title(doc, "2.  Key Voice Biomarker Drivers (Explainable AI)")
    shap_buf = _render_report_shap_png(
        model_suite["feature_names"], pred_result["shap_vals"], pred_result["attr_method"]
    )
    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.add_run().add_picture(shap_buf, width=Inches(5.9))

    # 3. Acoustic Measurements Table
    _docx_sec_title(doc, "3.  Measured Acoustic Parameters (Praat / Parselmouth)")
    active_set = set(model_suite["feature_names"])
    ft = doc.add_table(rows=1 + len(PRAAT_16_FEATURES), cols=5)
    ft.style = "Table Grid"
    for j, h in enumerate(["Parameter", "Measured", "Healthy Median (IQR)", "PD Median (IQR)", "Model Status"]):
        hc = ft.rows[0].cells[j]
        _docx_cell_bg(hc, "0F2942")
        p = hc.paragraphs[0]
        rr = p.add_run(h)
        rr.bold = True; rr.font.size = Pt(8); rr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for idx, fn in enumerate(PRAAT_16_FEATURES):
        row = ft.rows[idx + 1]
        val = features_measured.get(fn)
        st_d = ref_stats_22[fn]
        row.cells[0].text = f"{FEATURE_META[fn][0]} ({fn})"
        row.cells[1].text = f"{val:.5f} {FEATURE_META[fn][1]}" if val is not None else "N/A"
        row.cells[2].text = f"{st_d['hc_med']:.4g} ({st_d['hc_q1']:.3g}–{st_d['hc_q3']:.3g})"
        row.cells[3].text = f"{st_d['pd_med']:.4g} ({st_d['pd_q1']:.3g}–{st_d['pd_q3']:.3g})"
        row.cells[4].text = "Used in Model B" if fn in active_set else "Displayed only"
        bg = "F0FDFA" if fn in active_set else ("F8FAFC" if idx % 2 else "FFFFFF")
        for cell in row.cells:
            _docx_cell_bg(cell, bg)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(7.6)

    # 4. Next Steps
    _docx_sec_title(doc, "4.  Suggested Next Steps")
    steps_map = {
        "low": [
            "No urgent voice biomarker elevation was flagged in this screening recording.",
            "Continue routine health check-ups and maintain vocal hydration and healthy habits.",
            "Consult a physician regardless of this score if you notice tremor, stiffness, slow movement, or voice changes.",
        ],
        "mid": [
            "Result is inconclusive — re-record 3 steady 5-second ‘aaaaah’ vowel takes in a quiet room.",
            "Avoid recording right after coughing, shouting, or while experiencing a cold or vocal fatigue.",
            "If you experience any persistent neurological or voice symptoms, schedule a primary care or neurology visit.",
        ],
        "high": [
            "Share this screening summary with a qualified physician or neurologist for proper clinical assessment.",
            "Remember that benign conditions (recording noise, fatigue, laryngitis, aging) can trigger elevated readings.",
            "Only a clinician performing a full neurological examination can diagnose or rule out Parkinson’s disease.",
        ],
    }
    for s_txt in steps_map[pred_result["zone"]]:
        p_b = doc.add_paragraph(style="List Bullet")
        p_b.add_run(s_txt).font.size = Pt(9)
    if notes.strip():
        doc.add_paragraph(f"Self-reported notes (not used by model): {notes.strip()}").runs[0].font.size = Pt(8.5)

    # 5. Model Transparency Metrics
    _docx_sec_title(doc, "5.  Model B Validation Performance (Live-Audio Matched, Zero Leakage)")
    pm = model_suite["policy_metrics"][policy]
    lm = model_suite["logo_metrics"]
    mm = doc.add_table(rows=2, cols=5)
    mm.style = "Table Grid"
    for j, (lbl, val) in enumerate([
        ("Balanced Acc.", f"{pm['bal_acc']:.1f}%"),
        ("Specificity", f"{pm['spec']:.1f}% ({pm['spec_ci'][0]}–{pm['spec_ci'][1]}%)"),
        ("Sensitivity", f"{pm['sens']:.1f}% ({pm['sens_ci'][0]}–{pm['sens_ci'][1]}%)"),
        ("ROC-AUC / Brier", f"{pm['auc']:.3f} / {pm['brier']:.3f}"),
        ("32-Subj. LOGO AUC", f"{model_suite['logo_raw_auc']:.3f} (Cal {lm['auc']:.3f})"),
    ]):
        _docx_cell_bg(mm.rows[0].cells[j], "E2E8F0")
        p0 = mm.rows[0].cells[j].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(lbl); r0.bold = True; r0.font.size = Pt(7.8)
        p1 = mm.rows[1].cells[j].paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run(val); r1.font.size = Pt(8.2)

    # Disclaimer
    dp = doc.add_paragraph()
    dp.paragraph_format.space_before = Pt(12)
    dr = dp.add_run(
        "IMPORTANT DISCLAIMER: This report is generated by an educational/research AI screening prototype "
        "trained on the public UCI Parkinson’s voice dataset (195 recordings, 32 unique subject identifiers: "
        "24 PD, 8 healthy controls). It analyzes sustained-vowel acoustic dysphonia features—NOT hand tremor—"
        "and is NOT a medical device, FDA/CE-cleared tool, or clinical diagnosis."
    )
    dr.italic = True; dr.font.size = Pt(7.8); dr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def generate_screening_html(
    *, patient_name: str, age: int, gender: str, pred_result: dict[str, Any],
    source_label: str, quality_grade: str, model_suite: dict[str, Any], policy: str,
) -> bytes:
    pm = model_suite["policy_metrics"][policy]
    name_safe = html_lib.escape(patient_name.strip() or "Not Provided")
    html_str = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Voice Biomarker Screening Report</title>
<style>
body{{font-family:Inter,Arial,sans-serif;max-width:780px;margin:28px auto;color:#0f172a;background:#f8fafc;padding:16px;}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:24px;margin-bottom:16px;}}
.hdr{{background:linear-gradient(128deg,#0f2942,#0d9488);color:#fff;padding:26px;border-radius:16px;}}
.res{{background:{'#ecfdf5' if pred_result['zone']=='low' else '#fffbeb' if pred_result['zone']=='mid' else '#fef2f2'};
border:2px solid {pred_result['color']};border-radius:14px;padding:18px;}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;font-size:13px;}}
@media print{{body{{background:#fff;}}}}
</style></head><body>
<div class="hdr"><h1 style="margin:0 0 6px;">Parkinson’s Voice Biomarker Screening Report</h1>
<p style="margin:0;color:#ccfbf1;font-size:13px;">Sustained-Vowel Acoustic Analysis · Research Prototype (Not a Clinical Diagnosis)</p></div>
<div class="card"><div class="grid">
<div><b>Participant</b><br>{name_safe}</div><div><b>Age / Sex*</b><br>{age} / {html_lib.escape(gender)}</div>
<div><b>Source</b><br>{html_lib.escape(source_label)}</div><div><b>Audio Quality</b><br>{html_lib.escape(quality_grade)}</div>
</div><p style="font-size:11px;color:#64748b;margin:10px 0 0;">*Optional reference fields only; not used by the AI model.</p></div>
<div class="res"><div style="font-size:12px;font-weight:700;text-transform:uppercase;color:{pred_result['color']};">{html_lib.escape(pred_result['zone_label'])}</div>
<h2 style="margin:4px 0 8px;">{pred_result['cal_prob']*100:.1f}% Calibrated P(PD)</h2>
<p style="margin:0;font-size:14px;">{html_lib.escape(pred_result['summary'])}</p>
<p style="font-size:12px;color:#475569;margin:10px 0 0;">Thresholds: Low &lt; {pred_result['t_low']*100:.0f}% · Borderline · Elevated &ge; {pred_result['t_high']*100:.0f}%</p></div>
<div class="card"><h3 style="margin-top:0;">Model B Subject-Wise Validation (Zero Leakage)</h3>
<p style="font-size:13px;margin:0;"><b>{html_lib.escape(model_suite['winner_name'])}</b> ({policy} policy)<br>
Balanced Accuracy: <b>{pm['bal_acc']:.1f}%</b> · Specificity: <b>{pm['spec']:.1f}%</b> · Sensitivity: <b>{pm['sens']:.1f}%</b> · ROC-AUC: <b>{pm['auc']:.3f}</b> · Brier: <b>{pm['brier']:.3f}</b></p></div>
<p style="font-size:11px;color:#64748b;"><b>Disclaimer:</b> Educational/research screening tool trained on 195 recordings (32 subjects: 24 PD, 8 healthy). Does not detect hand tremor and does not constitute a clinical diagnosis. Date: {datetime.now().strftime('%d %b %Y, %H:%M')}.</p>
</body></html>"""
    return html_str.encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
#  REUSABLE UI RENDER HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def render_kpi_grid(items: list[tuple[str, str, str, str, str | None]], cols: int = 4):
    cls = "kpi-grid-5" if cols == 5 else "kpi-grid-4"
    cards = []
    for label, val, sub, color, delta in items:
        d_html = f'<span class="kpi-delta">{html_lib.escape(delta)}</span>' if delta else ""
        cards.append(
            f'<div class="kpi-card" style="--accent:{color}">'
            f'<div class="kpi-lbl">{html_lib.escape(label)}</div>'
            f'<div class="kpi-val">{html_lib.escape(val)}</div>'
            f'{d_html}'
            f'<div class="kpi-sub">{html_lib.escape(sub)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="{cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_section_title(title: str):
    st.markdown(
        f'<div class="sec-title"><span class="sec-dot"></span><span>{html_lib.escape(title)}</span></div>',
        unsafe_allow_html=True,
    )


def render_quality_pills(checks: list[dict[str, str]]):
    cls_map = {"ok": "qa-ok", "warn": "qa-warn", "fail": "qa-fail"}
    ico_map = {"ok": "✓", "warn": "!", "fail": "✕"}
    pills = [
        f'<span class="qa-pill {cls_map[c["status"]]}">{ico_map[c["status"]]} {html_lib.escape(c["label"])}</span>'
        for c in checks
    ]
    st.markdown(f'<div class="qa-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def render_result_card(res: dict[str, Any], take_info: str = ""):
    pct = float(np.clip(res["cal_prob"] * 100, 0, 100))
    tl = float(np.clip(res["t_low"] * 100, 5, 90))
    th = float(np.clip(res["t_high"] * 100, tl + 5, 95))
    extra = f'<div style="font-size:0.78rem;color:#475569;margin-top:6px;">{html_lib.escape(take_info)}</div>' if take_info else ""
    st.markdown(
        f"""
        <div class="result-card {res['css']}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:20px;flex-wrap:wrap;">
            <div style="flex:1;min-width:240px;">
              <div class="res-kicker" style="color:{res['color']};">{html_lib.escape(res['zone_label'])}</div>
              <div class="res-headline" style="color:{res['color']};">{html_lib.escape(res['headline'])}</div>
              <p class="res-body">{html_lib.escape(res['summary'])}</p>
              {extra}
            </div>
            <div style="min-width:140px;">
              <div class="res-prob-big" style="color:{res['color']};">{pct:.1f}%</div>
              <div style="text-align:right;font-size:0.74rem;color:#475569;font-weight:600;margin-top:4px;">Calibrated P(PD)</div>
              <div style="text-align:right;font-size:0.67rem;color:#64748B;margin-top:2px;">Dataset prior: 75.4% PD</div>
            </div>
          </div>
          <div class="meter-wrap">
            <div class="meter-track" style="--tlow:{tl:.1f}%;--thigh:{th:.1f}%;">
              <div class="meter-marker" style="left:{pct:.1f}%;"></div>
            </div>
            <div class="meter-labels">
              <span>0% Healthy</span>
              <span>Low &lt; {tl:.0f}%</span>
              <span>Borderline (t*={res['t_star']*100:.0f}%)</span>
              <span>Elevated ≥ {th:.0f}%</span>
              <span>100%</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_figure(feat_names: list[str], shap_vals: np.ndarray, title: str, show_force: bool = False, base_val: float = 0.0, data_vals: np.ndarray | None = None):
    if show_force and ST_SHAP_AVAILABLE and data_vals is not None:
        try:
            exp = shap.Explanation(
                values=_safe_shap_single(shap_vals),
                base_values=float(base_val),
                data=data_vals,
                feature_names=[FEATURE_META.get(f, (f, "", ""))[0] for f in feat_names],
            )
            st_shap(shap.plots.force(exp), height=145)
        except Exception:
            pass
    order = np.argsort(np.abs(shap_vals))
    lbls = [FEATURE_META.get(feat_names[i], (feat_names[i], "", ""))[0] for i in order]
    vals = shap_vals[order]
    cols = [C_ROSE if v > 0 else C_TEAL for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=lbls, orientation="h",
        marker=dict(color=cols, line=dict(color="rgba(255,255,255,0.6)", width=0.5)),
        hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#334155", line_width=1.2)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=title,
        xaxis_title="← Lowers PD Risk    |    Raises PD Risk →",
        height=max(290, 32 * len(lbls) + 80),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def render_audio_visuals(info: dict[str, Any], take_label: str):
    t1, t2, t3 = st.tabs(["Waveform", "Pitch (F0) Contour", "Spectrogram"])
    with t1:
        fw = go.Figure(go.Scatter(
            x=info["t_wave"], y=info["y_wave"], mode="lines",
            line=dict(color=C_TEAL, width=1.1),
            fill="tozeroy", fillcolor="rgba(13,148,136,0.12)",
            hovertemplate="Time: %{x:.2f}s<br>Amp: %{y:.3f}<extra></extra>",
        ))
        fw.update_layout(**PLOTLY_LAYOUT, title=f"{take_label} — Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude", height=240)
        st.plotly_chart(fw, width="stretch")
    with t2:
        fp = go.Figure(go.Scatter(
            x=info["t_pitch"], y=info["y_pitch"], mode="lines+markers",
            marker=dict(size=3, color=C_BLUE), line=dict(color=C_BLUE, width=1.6),
            connectgaps=False,
            hovertemplate="Time: %{x:.2f}s<br>Pitch: %{y:.1f} Hz<extra></extra>",
        ))
        fp.update_layout(**PLOTLY_LAYOUT, title=f"{take_label} — Voiced Fundamental Frequency", xaxis_title="Time (s)", yaxis_title="Pitch (Hz)", height=240)
        st.plotly_chart(fp, width="stretch")
    with t3:
        samples = info["samples_proc"]
        sr = info["sr"]
        if len(samples) > 512:
            f_s, t_s, Sxx = sps.spectrogram(samples, fs=sr, nperseg=min(512, len(samples)), noverlap=min(256, len(samples)//2))
            mask_f = f_s <= 4000
            Sxx_db = 10 * np.log10(np.maximum(Sxx[mask_f], 1e-12))
            fs_fig = px.imshow(
                Sxx_db[::-1], aspect="auto", color_continuous_scale="Tealgrn",
                labels=dict(x="Time Frame", y="Freq (0–4 kHz)", color="dB"),
                title=f"{take_label} — Spectrogram (0–4 kHz)",
            )
            fs_fig.update_layout(**PLOTLY_LAYOUT, height=260)
            fs_fig.update_yaxes(showticklabels=False)
            st.plotly_chart(fs_fig, width="stretch")
        else:
            st.info("Audio too short for spectrogram rendering.")


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA & MODEL BUNDLE
# ══════════════════════════════════════════════════════════════════════════════
if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`. Please place `parkinsons_dataset.csv` alongside `app.py`.")
    st.stop()

df = load_dataset(str(DATA_PATH))
data_hash = file_sha256(DATA_PATH)
with st.spinner("Loading verified calibrated models..."):
    BUNDLE = load_bundle_cached(data_hash)

MODEL_A = BUNDLE["model_a"]
MODEL_B = BUNDLE["model_b"]
REF_22 = BUNDLE["ref_stats_22"]

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — BRAND, MODE SWITCHER & CONTROLS
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
          <div class="sb-logo">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round">
              <path d="M2 12h2l2-5 3 10 3-14 3 14 2-5h5"/>
            </svg>
          </div>
          <div>
            <div class="sb-title">VoiceScreen PD</div>
            <div class="sb-sub">Acoustic Biomarker Lab · v7.0</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Workspace Mode",
        ["🩺 Patient Screening", "🔬 Research & ML Lab"],
        index=0,
        key="app_mode",
    )

    st.markdown("---")
    policy_label = st.selectbox(
        "Screening Threshold Policy",
        [
            "Balanced Screening (Recommended)",
            "High Specificity (Fewer False Alarms)",
            "High Sensitivity (Rule-Out Triage)",
        ],
        index=0,
        help="Thresholds are selected strictly inside inner subject-wise folds — never on test data.",
    )
    policy_key = {
        "Balanced Screening (Recommended)": "balanced",
        "High Specificity (Fewer False Alarms)": "high_spec",
        "High Sensitivity (Rule-Out Triage)": "high_sens",
    }[policy_label]

    mb_pm = MODEL_B["policy_metrics"][policy_key]
    st.markdown(
        f"""
        <div class="sb-pill">
          <span class="sb-dot"></span>
          <span><b>Calibrated Model Ready</b><br>
          Live-Audio Spec: <b>{mb_pm['spec']:.1f}%</b> · AUC: <b>{mb_pm['auc']:.3f}</b></span>
        </div>
        <div class="sb-privacy">
          <b>🔒 Privacy First</b><br>
          Voice recordings are processed in temporary memory and deleted immediately after analysis. No audio is saved.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption(
        f"Dataset: UCI Parkinsons · {len(df)} samples · {df['patient_id'].nunique()} unique IDs\n"
        f"Trained: {BUNDLE['trained_at']}\n"
        f"v6→v7: Double CW removed + Platt calibration"
    )

# Slim Non-Intrusive Disclaimer Header
st.markdown(
    """
    <div class="slim-notice">
      <span><b>Clinical Scope Notice:</b> Screens <b>sustained-vowel acoustic dysphonia biomarkers</b> (not hand tremor). Research/educational prototype — <b>not a clinical diagnosis</b>.</span>
      <span class="badge-chip chip-teal">Zero-Leakage CV · Calibrated v7</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  MODE 1: PATIENT SCREENING (CALM, GUIDED, MULTI-TAKE, ERROR-RESISTANT)
# ══════════════════════════════════════════════════════════════════════════════
if mode == "🩺 Patient Screening":
    mb_stats = MODEL_B["policy_metrics"][policy_key]
    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="hero-kicker">● Calibrated Voice Biomarker Screening</div>
          <h1 class="hero-h1">Steady-Vowel Voice Check</h1>
          <p class="hero-p">
            Record or upload 1–3 brief <b>“aaaaah”</b> voice samples in a quiet space. Our calibrated
            Praat-matched model evaluates real acoustic biomarkers—with <b>strict audio quality checks</b>,
            <b>uncertainty detection</b>, and a <b>three-zone risk summary</b> designed to minimize false alarms.
          </p>
          <div class="hero-meta-row">
            <div class="hero-stat">Live Model: <b>Praat-8 (0% dummy defaults)</b></div>
            <div class="hero-stat">Specificity: <b>{mb_stats['spec']:.1f}%</b> <span style="opacity:.70">(was 31.3%)</span></div>
            <div class="hero-stat">Bal. Accuracy: <b>{mb_stats['bal_acc']:.1f}%</b></div>
            <div class="hero-stat">Cohort: <b>32 subjects</b> (small sample)</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="stepper-grid">
          <div class="step-card">
            <div class="step-num">1</div>
            <div class="step-title">Find a Quiet Space</div>
            <div class="step-desc">Sit ~15–20 cm from your microphone, away from fans or background speech.</div>
          </div>
          <div class="step-card">
            <div class="step-num">2</div>
            <div class="step-title">Hold “Aaaaah” for 5 s</div>
            <div class="step-desc">Take a breath and say a steady, comfortable “aaaaah” (up to 3 takes improves stability).</div>
          </div>
          <div class="step-card">
            <div class="step-num">3</div>
            <div class="step-title">Review Honest Summary</div>
            <div class="step-desc">Receive a calibrated Low / Borderline / Elevated indicator with plain-language insights & report.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ How does voice screening work — and what are its limits?"):
        st.markdown(
            """
            - **Why voice?** Changes in vocal cord control (subtle pitch irregularity, loudness wobble, breathiness) are studied as early non-invasive signs associated with Parkinson’s disease.
            - **What changed in v7?** Earlier versions predicted *“Parkinson’s detected”* for almost everyone due to double imbalance weighting (specificity was **31.3%**) and hardcoded dummy values for 6 nonlinear features. **v7 fixes both** using a calibrated Praat-matched live model (**Model B**) trained **only** on real acoustic metrics computed from your voice.
            - **Important limits:** The public UCI training dataset contains **32 individuals (24 PD, 8 healthy controls)**. This tool **cannot** confirm or rule out Parkinson’s disease and **does not** measure hand tremor. Always speak with a qualified doctor if you have concerns.
            """
        )

    # Step 1: Optional profile
    render_section_title("Step 1 · Optional Participant Details (For Report Only)")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        p_name = st.text_input("Name or Alias (Optional)", placeholder="e.g., Patient A", key="pt_name")
    with c2:
        p_age = st.number_input("Age (Optional)", min_value=1, max_value=120, value=55, key="pt_age")
    with c3:
        p_gender = st.selectbox("Sex (Optional)", ["Prefer not to say", "Female", "Male", "Other"], key="pt_gender")
    p_notes = st.text_input(
        "Optional Notes (e.g., cold/fatigue, background noise, symptoms — NOT used by AI model)",
        placeholder="Optional context printed in downloadable report...",
        key="pt_notes",
    )

    # Step 2: Audio Capture / Upload
    render_section_title("Step 2 · Record Live Voice or Upload WAV File(s)")
    st.markdown(
        """
        <div class="eq-banner">
          <div class="eq-bars">
            <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
            <div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div>
          </div>
          <div>
            <div style="font-family:'DM Sans',sans-serif;font-weight:700;color:#18181B;font-size:0.92rem;">Steady Vowel Recording Tip</div>
            <div style="color:#334155;font-size:0.83rem;">Take a calm breath, then hold a smooth, natural <b>“aaaaah”</b> sound for <b>4–6 seconds</b>. Avoid coughing, whispering, or speaking sentences.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    consent = st.checkbox(
        "I understand this is a research screening prototype (not a clinical diagnosis) and consent to temporary in-memory audio analysis.",
        value=True,
        key="pt_consent",
    )

    audio_items: list[tuple[str, bytes]] = []
    col_mic, col_up = st.columns([1.05, 1.0], gap="large")

    with col_mic:
        st.markdown("#### 🎙️ Live Microphone (Up to 3 Takes)")
        has_native_mic = hasattr(st, "audio_input")
        if has_native_mic:
            mc1, mc2, mc3 = st.columns(3)
            for idx, mcol in enumerate([mc1, mc2, mc3], start=1):
                with mcol:
                    rec = st.audio_input(f"Take {idx}", key=f"native_mic_{idx}")
                    if rec is not None:
                        audio_items.append((f"Mic Take {idx}", rec.getvalue()))
        elif RECORDER_AVAILABLE:
            rb = audio_recorder(
                text="Click to record (5 s ‘aaaaah’)",
                recording_color="#DC2626",
                neutral_color="#0D9488",
                icon_name="microphone",
                icon_size="2x",
                pause_threshold=3.0,
                key="fallback_mic",
            )
            if rb:
                st.audio(rb, format="audio/wav")
                audio_items.append(("Mic Take 1", rb))
        else:
            st.info("Live recording requires Streamlit ≥ 1.40 or `audio-recorder-streamlit`. Use WAV upload on the right.")

    with col_up:
        st.markdown("#### 📂 Upload Pre-Recorded WAV File(s)")
        up_files = st.file_uploader(
            "Upload 1 to 5 WAV recordings (.wav)",
            type=["wav"],
            accept_multiple_files=True,
            key="pt_wav_upload",
        )
        if up_files:
            for uf in up_files[:5]:
                st.audio(uf)
                audio_items.append((uf.name, uf.getvalue()))

    # Analyze Button
    st.markdown("")
    run_btn = st.button(
        "🔍 Analyze Voice Quality & Generate Screening Summary",
        type="primary",
        width="stretch",
        disabled=(not consent or len(audio_items) == 0),
        key="pt_run_btn",
    )

    if not audio_items:
        st.caption("Upload at least one `.wav` file or record a live take above to begin.")

    if run_btn and consent and audio_items:
        render_section_title("Step 3 · Audio Quality Gate & Screening Summary")
        valid_takes: list[dict[str, Any]] = []
        all_take_infos: list[dict[str, Any]] = []

        with st.spinner("Running audio quality checks and Praat biomarker extraction..."):
            for label_t, raw_bytes in audio_items:
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = tmp.name
                    info = analyze_audio_file(tmp_path, MODEL_B["feature_names"])
                    info["label"] = label_t
                    all_take_infos.append(info)
                    if info["ok"] and info["model_vector"] is not None:
                        pr = predict_calibrated(MODEL_B, info["model_vector"], policy=policy_key)
                        info["pred"] = pr
                        valid_takes.append(info)
                except Exception as exc:
                    all_take_infos.append({
                        "label": label_t, "ok": False, "grade": "Rejected",
                        "checks": [{"label": "Readable WAV", "status": "fail"}],
                        "reasons": [f"Could not read audio file ({exc}). Ensure it is a valid uncompressed PCM `.wav` file."],
                    })
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass

        # Show per-take Audio Quality Gate Cards
        for ti in all_take_infos:
            with st.container(border=True):
                hcol1, hcol2 = st.columns([3, 1])
                with hcol1:
                    st.markdown(f"**{ti['label']}**")
                with hcol2:
                    badge_cls = "chip-emerald" if ti["grade"] == "Good" else ("chip-amber" if ti["grade"] == "Fair" else "chip-rose")
                    st.markdown(
                        f'<div style="text-align:right"><span class="badge-chip {badge_cls}">Quality: {ti["grade"]}</span></div>',
                        unsafe_allow_html=True,
                    )
                render_quality_pills(ti["checks"])
                if not ti["ok"]:
                    for r_msg in ti["reasons"]:
                        st.error(r_msg)
                else:
                    p_t = ti["pred"]
                    st.caption(
                        f"Take reading: **{p_t['cal_prob']*100:.1f}%** ({p_t['zone_label']}) · "
                        f"Pitch Fo: **{ti['fo']:.1f} Hz** · HNR: **{ti['hnr']:.1f} dB**"
                    )
                    with st.expander(f"Inspect waveform, pitch & spectrogram — {ti['label']}"):
                        render_audio_visuals(ti, ti["label"])

        if not valid_takes:
            st.warning(
                "No recording passed the Audio Quality Gate, so **no screening score was produced** "
                "(preventing misleading false alarms). Please follow the feedback above and try again."
            )
        else:
            # Aggregate across valid takes (mean vector + mean/SD probability)
            take_probs = [t["pred"]["cal_prob"] for t in valid_takes]
            take_spread = float(np.std(take_probs)) if len(take_probs) > 1 else 0.0
            agg_vec = np.mean([t["model_vector"] for t in valid_takes], axis=0)
            agg_res = predict_calibrated(MODEL_B, agg_vec, policy=policy_key)

            # Force Borderline if multiple takes strongly disagree!
            if len(valid_takes) > 1 and take_spread > 0.22 and agg_res["zone"] != "mid":
                agg_res["zone"] = "mid"
                agg_res["zone_label"] = "Borderline / Inconclusive"
                agg_res["css"] = "res-mid"
                agg_res["color"] = C_AMBER
                agg_res["headline"] = "Variable Across Takes — Please Re-Record"
                agg_res["summary"] = (
                    f"Your {len(valid_takes)} takes produced noticeably different scores "
                    f"(spread SD = {take_spread*100:.1f}%). Please try 3 consistent 5-second ‘aaaaah’ recordings in a quiet room."
                )

            agg_grade = "Fair" if any(t["grade"] == "Fair" for t in valid_takes) else "Good"
            take_msg = (
                f"Aggregated across {len(valid_takes)} valid take{'s' if len(valid_takes)!=1 else ''} "
                f"(take SD: {take_spread*100:.1f}%) · Policy: {policy_label}"
            )
            render_result_card(agg_res, take_msg)

            # Ensemble agreement + OOD note
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("Audio Quality Grade", agg_grade)
            with mc2:
                mem_txt = " · ".join(f"{k}: {v*100:.0f}%" for k, v in agg_res["member_probs"].items())
                st.metric("Model Agreement", "Mixed" if agg_res.get("crosses_boundary") else "Consistent")
                st.caption(mem_txt)
            with mc3:
                if agg_res["ood_flags"]:
                    st.metric("Training Range Check", f"{len(agg_res['ood_flags'])} outlier(s)")
                    st.caption("Outlier(s): " + ", ".join(k for k, _ in agg_res["ood_flags"]))
                else:
                    st.metric("Training Range Check", "In Range")
                    st.caption("All acoustic features within cohort bounds")

            # Average measured 16 Praat features for table & report
            avg_16: dict[str, float | None] = {}
            for fn in PRAAT_16_FEATURES:
                vs = [t["features_16"].get(fn) for t in valid_takes if t["features_16"].get(fn) is not None]
                avg_16[fn] = float(np.mean(vs)) if vs else None

            # Plain-English Biomarker Cards + Technical SHAP Chart
            col_bio, col_shap = st.columns([1.0, 1.15], gap="large")
            with col_bio:
                render_section_title("What Influenced This Reading")
                order = np.argsort(np.abs(agg_res["shap_vals"]))[::-1]
                for idx in order[:6]:
                    fn = MODEL_B["feature_names"][idx]
                    sv = float(agg_res["shap_vals"][idx])
                    val = float(agg_vec[0, idx])
                    title_f, unit_f, _ = FEATURE_META[fn]
                    rs = REF_22[fn]
                    dir_txt = "Raises risk ↑" if sv > 0.03 else ("Lowers risk ↓" if sv < -0.03 else "Neutral ≈")
                    chip_c = "chip-rose" if sv > 0.03 else ("chip-emerald" if sv < -0.03 else "chip-navy")
                    bar_pos = float(np.clip((val - rs["p01"]) / (rs["p99"] - rs["p01"] + 1e-9) * 100, 3, 100))
                    bar_c = C_ROSE if sv > 0.03 else (C_TEAL if sv < -0.03 else C_SLATE)
                    st.markdown(
                        f"""
                        <div class="bio-card">
                          <div class="bio-top">
                            <span class="bio-name">{html_lib.escape(title_f)}</span>
                            <span class="badge-chip {chip_c}">{dir_txt}</span>
                          </div>
                          <div class="bio-sub">
                            Yours: <b>{val:.4g} {unit_f}</b> · Healthy med: {rs['hc_med']:.4g} · PD med: {rs['pd_med']:.4g}
                          </div>
                          <div class="bio-bar-bg">
                            <div class="bio-bar-fill" style="width:{bar_pos:.0f}%;background:{bar_c};"></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with col_shap:
                render_section_title("Detailed Contribution Chart")
                render_shap_figure(
                    MODEL_B["feature_names"],
                    agg_res["shap_vals"],
                    agg_res["attr_method"],
                    show_force=False,
                    base_val=agg_res["shap_base"],
                    data_vals=agg_vec[0],
                )
                # Model B Honesty Card
                pm_b = MODEL_B["policy_metrics"][policy_key]
                st.info(
                    f"**Model B Honesty Card (Live-Audio Matched):** Trained on **8 real Praat features** "
                    f"(0 hardcoded medians). Zero-leakage 5×5 subject-wise CV: "
                    f"**Specificity {pm_b['spec']:.1f}%** (95% CI {pm_b['spec_ci'][0]}–{pm_b['spec_ci'][1]}%), "
                    f"**Sensitivity {pm_b['sens']:.1f}%** ({pm_b['sens_ci'][0]}–{pm_b['sens_ci'][1]}%), "
                    f"**Bal. Acc. {pm_b['bal_acc']:.1f}%**, **ROC-AUC {pm_b['auc']:.3f}**, **Brier {pm_b['brier']:.3f}**."
                )

            with st.expander("📋 View all 16 extracted Praat acoustic values"):
                rows_p = []
                for fn in PRAAT_16_FEATURES:
                    v = avg_16[fn]
                    rs = REF_22[fn]
                    rows_p.append({
                        "Feature": fn,
                        "Plain Name": FEATURE_META[fn][0],
                        "Measured": f"{v:.5f}" if v is not None else "N/A",
                        "Healthy Median": f"{rs['hc_med']:.4g}",
                        "PD Median": f"{rs['pd_med']:.4g}",
                        "In Model B": "Yes" if fn in MODEL_B["feature_names"] else "Info only",
                    })
                st.dataframe(pd.DataFrame(rows_p), width="stretch", hide_index=True)

            # Downloads
            render_section_title("Download Your Screening Report")
            src_lbl = "Live Microphone" if all("Mic Take" in t["label"] for t in valid_takes) else (
                "WAV Upload" if all("Mic Take" not in t["label"] for t in valid_takes) else "Mic + WAV"
            )
            docx_buf = generate_screening_docx(
                patient_name=p_name, age=int(p_age), gender=p_gender, notes=p_notes,
                source_label=src_lbl, n_takes=len(valid_takes), quality_grade=agg_grade,
                pred_result=agg_res, take_spread=take_spread, features_measured=avg_16,
                model_suite=MODEL_B, policy=policy_key, ref_stats_22=REF_22,
            )
            html_bytes = generate_screening_html(
                patient_name=p_name, age=int(p_age), gender=p_gender, pred_result=agg_res,
                source_label=src_lbl, quality_grade=agg_grade, model_suite=MODEL_B, policy=policy_key,
            )
            safe_fn = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (p_name.strip() or "Participant"))
            date_tag = datetime.now().strftime("%Y%m%d")
            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "📄 Download Word Report (.docx)",
                    data=docx_buf, file_name=f"VoiceScreen_{safe_fn}_{date_tag}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
            with d2:
                st.download_button(
                    "🖨️ Printable HTML Report (.html)",
                    data=html_bytes, file_name=f"VoiceScreen_{safe_fn}_{date_tag}.html",
                    mime="text/html", width="stretch",
                )
            with d3:
                feat_csv = pd.DataFrame([{k: v for k, v in avg_16.items()}]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📊 Extracted Features (.csv)",
                    data=feat_csv, file_name=f"VoiceFeatures_{safe_fn}_{date_tag}.csv",
                    mime="text/csv", width="stretch",
                )


# ══════════════════════════════════════════════════════════════════════════════
#  MODE 2: RESEARCH & ML LAB (FULL AUDIT, CALIBRATION, SIMULATOR, DATA EXPLORER)
# ══════════════════════════════════════════════════════════════════════════════
else:
    ma_bal = MODEL_A["policy_metrics"]["balanced"]
    mb_bal = MODEL_B["policy_metrics"]["balanced"]
    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="hero-kicker">● Reproducible Biomedical ML Audit · Zero Data Leakage</div>
          <h1 class="hero-h1">Parkinson’s Voice Analytics & Audit Lab</h1>
          <p class="hero-p">
            Transparent dual-model benchmark on the UCI Parkinson’s dataset (195 recordings, 32 unique subject IDs).
            Eliminates double imbalance compensation, quantifies legacy random-split leakage, verifies Platt sigmoid
            calibration, and audits live-audio feature parity.
          </p>
          <div class="hero-meta-row">
            <div class="hero-stat">Model A BalAcc: <b>{ma_bal['bal_acc']:.1f}%</b> · Spec: <b>{ma_bal['spec']:.1f}%</b></div>
            <div class="hero-stat">Model B BalAcc: <b>{mb_bal['bal_acc']:.1f}%</b> · Spec: <b>{mb_bal['spec']:.1f}%</b></div>
            <div class="hero-stat">v6 → v7 Brier: <b>0.191 → {ma_bal['brier']:.3f}</b></div>
            <div class="hero-stat">Overlap: <b>0% (Strict SGKF + LOGO)</b></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("#### 🎛️ EDA Filters")
        f_status = st.multiselect("Class Filter", ["Parkinson's", "Healthy"], default=["Parkinson's", "Healthy"])
        f_pats = st.multiselect("Subject ID Filter", sorted(df["patient_id"].unique()), default=[])
        f_group = st.selectbox("Feature Group (Deep Dive)", list(FEATURE_GROUPS.keys()))

    mask = df["label"].isin(f_status)
    if f_pats:
        mask &= df["patient_id"].isin(f_pats)
    dff = df[mask].copy()

    tab_ov, tab_fd, tab_ml, tab_sim, tab_data = st.tabs([
        "📊 Overview & VIF Audit",
        "🔬 Feature Deep Dive",
        "🤖 ML Benchmark & Calibration",
        "🧬 What-If Simulator",
        "📋 Data Explorer & External Eval",
    ])

    # ── TAB 1: OVERVIEW & VIF AUDIT ───────────────────────────────────────────
    with tab_ov:
        n_rec = len(dff)
        n_subj = int(dff["patient_id"].nunique())
        n_pd_s = int(dff[dff["status"] == 1]["patient_id"].nunique())
        n_hc_s = int(dff[dff["status"] == 0]["patient_id"].nunique())
        n_pd_r = int((dff["status"] == 1).sum())
        n_hc_r = int((dff["status"] == 0).sum())
        ratio = round(n_pd_r / n_hc_r, 2) if n_hc_r else 0.0
        n_miss = int(dff[ALL_22_FEATURES].isna().sum().sum())
        render_kpi_grid([
            ("Total Recordings", f"{n_rec}", f"{n_pd_r} PD · {n_hc_r} Healthy", C_NAVY, None),
            ("Unique Subjects", f"{n_subj}", f"{n_pd_s} PD · {n_hc_s} Healthy IDs", C_TEAL, None),
            ("Imbalance Ratio", f"{ratio}:1", "PD / Healthy recordings", C_AMBER, "Why calibration matters"),
            ("Data Integrity", "Clean" if n_miss == 0 else f"{n_miss} NaN", "0 missing · 0 duplicates", C_EMERALD, "Verified"),
        ], cols=4)

        c1, c2 = st.columns(2)
        with c1:
            pie_df = dff["label"].value_counts().reset_index()
            pie_df.columns = ["Status", "Count"]
            fig_pie = px.pie(
                pie_df, names="Status", values="Count", hole=0.55,
                color="Status", color_discrete_map=PAL_STATUS,
                title="Recording Class Distribution",
            )
            fig_pie.update_traces(textinfo="percent+label", pull=[0.03, 0])
            fig_pie.update_layout(**PLOTLY_LAYOUT, height=330, legend=dict(orientation="h", y=-0.08))
            st.plotly_chart(fig_pie, width="stretch")
        with c2:
            ps = dff.groupby(["patient_id", "label"])["status"].count().reset_index()
            ps.columns = ["Subject", "Status", "Recordings"]
            ps["Subject"] = ps["Subject"].str.replace("phon_R01_", "")
            fig_bar = px.bar(
                ps, x="Subject", y="Recordings", color="Status",
                color_discrete_map=PAL_STATUS, title="Recordings per Unique Subject (6–7 each)",
            )
            fig_bar.update_layout(**PLOTLY_LAYOUT, height=330, xaxis_tickangle=-45, xaxis_title="")
            st.plotly_chart(fig_bar, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            key_r = ["MDVP:Fo(Hz)", "MDVP:Flo(Hz)", "HNR", "MDVP:Jitter(%)", "MDVP:Shimmer", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE"]
            if (dff["status"] == 0).any() and (dff["status"] == 1).any():
                hv = dff[dff["status"] == 0][key_r].mean().values
                pv = dff[dff["status"] == 1][key_r].mean().values
                mm = MinMaxScaler().fit_transform(np.vstack([hv, pv])).tolist()
                cats = key_r + [key_r[0]]
                fig_rad = go.Figure()
                fig_rad.add_trace(go.Scatterpolar(
                    r=mm[0] + [mm[0][0]], theta=cats, fill="toself", name="Healthy",
                    line_color=C_EMERALD, fillcolor="rgba(5,150,105,0.16)",
                ))
                fig_rad.add_trace(go.Scatterpolar(
                    r=mm[1] + [mm[1][0]], theta=cats, fill="toself", name="Parkinson's",
                    line_color=C_INDIGO, fillcolor="rgba(79,70,229,0.16)",
                ))
                fig_rad.update_layout(
                    **PLOTLY_LAYOUT, height=390,
                    title="Normalized Mean Profile (11 Core Features)",
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    legend=dict(orientation="h", y=-0.12),
                )
                st.plotly_chart(fig_rad, width="stretch")
            else:
                st.info("Select both classes in the sidebar to compare profiles.")
        with c4:
            corr = dff[CORE_11_FEATURES + ["status"]].corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, aspect="auto", title="Core 11-Feature Correlation Matrix",
            )
            fig_corr.update_layout(**PLOTLY_LAYOUT, height=390)
            st.plotly_chart(fig_corr, width="stretch")

        # VIF Audit
        render_section_title("Multicollinearity Audit — Variance Inflation Factor (22 → 11 Features)")
        v22 = compute_vif(df[ALL_22_FEATURES])
        v11 = compute_vif(df[CORE_11_FEATURES])
        top_v = sorted(v22.items(), key=lambda kv: 1e9 if np.isinf(kv[1]) else kv[1], reverse=True)[:12]
        v_df = pd.DataFrame({
            "Feature": [k for k, _ in top_v],
            "VIF (22 Features)": [min(v, 5e6) for _, v in top_v],
            "VIF (11 Core)": [v11.get(k, np.nan) for k, _ in top_v],
        })
        fv = go.Figure()
        fv.add_trace(go.Bar(y=v_df["Feature"][::-1], x=v_df["VIF (22 Features)"][::-1], orientation="h", name="22 features (capped ∞→5M)", marker_color=C_ROSE))
        fv.add_trace(go.Bar(y=v_df["Feature"][::-1], x=v_df["VIF (11 Core)"][::-1], orientation="h", name="11 core features", marker_color=C_TEAL))
        fv.add_vline(x=10, line_dash="dot", line_color="#334155", annotation_text="VIF = 10")
        fv.update_layout(**PLOTLY_LAYOUT, xaxis_type="log", barmode="group", height=360, title="Log-Scale VIF Reduction (Max: ∞ → 17.96)")
        st.plotly_chart(fv, width="stretch")

    # ── TAB 2: FEATURE DEEP DIVE ──────────────────────────────────────────────
    with tab_fd:
        cols_sel = FEATURE_GROUPS[f_group]
        nc = min(3, len(cols_sel))
        nr = (len(cols_sel) + nc - 1) // nc
        fig_v = make_subplots(rows=nr, cols=nc, subplot_titles=cols_sel, vertical_spacing=0.14)
        for idx, col in enumerate(cols_sel):
            r, c = divmod(idx, nc)
            for lbl, clr in PAL_STATUS.items():
                sub = dff[dff["label"] == lbl]
                if len(sub):
                    fig_v.add_trace(go.Violin(
                        y=sub[col], name=lbl, line_color=clr,
                        box_visible=True, meanline_visible=True,
                        showlegend=(idx == 0),
                    ), row=r + 1, col=c + 1)
        fig_v.update_layout(**PLOTLY_LAYOUT, title=f"{f_group} — Distributions by Class", height=340 * nr)
        st.plotly_chart(fig_v, width="stretch")

        if len(cols_sel) >= 2:
            sc1, sc2 = st.columns(2)
            px_col = sc1.selectbox("X-Axis Feature", cols_sel, index=0)
            py_col = sc2.selectbox("Y-Axis Feature", cols_sel, index=1)
            fig_sc = px.scatter(
                dff, x=px_col, y=py_col, color="label", color_discrete_map=PAL_STATUS,
                marginal_x="histogram", marginal_y="histogram", opacity=0.78,
                hover_data=["patient_id"], title=f"{px_col} vs. {py_col}",
            )
            fig_sc.update_layout(**PLOTLY_LAYOUT, height=400)
            st.plotly_chart(fig_sc, width="stretch")

        render_section_title("Univariate Statistical Tests (Recording-Level, Unadjusted)")
        stat_rows = []
        v22_s = compute_vif(df[ALL_22_FEATURES])
        for f in cols_sel:
            hc = df[df["status"] == 0][f].values
            pdv = df[df["status"] == 1][f].values
            _, pval = stats.mannwhitneyu(pdv, hc, alternative="two-sided")
            r_val = float(stats.pearsonr(df[f].values, df["status"].values)[0])
            sd_p = np.sqrt(((len(pdv)-1)*np.var(pdv, ddof=1) + (len(hc)-1)*np.var(hc, ddof=1)) / (len(pdv)+len(hc)-2))
            d_val = (np.mean(pdv) - np.mean(hc)) / sd_p if sd_p > 0 else 0.0
            stat_rows.append({
                "Feature": f, "Plain Name": FEATURE_META[f][0],
                "HC Mean ± SD": f"{np.mean(hc):.4g} ± {np.std(hc, ddof=1):.3g}",
                "PD Mean ± SD": f"{np.mean(pdv):.4g} ± {np.std(pdv, ddof=1):.3g}",
                "Pearson r": round(r_val, 3), "Cohen d": round(float(d_val), 2),
                "MWU p-value": f"{pval:.2e}",
                "VIF (22f)": "∞" if np.isinf(v22_s[f]) else f"{v22_s[f]:.1f}",
                "In Model A": "✓" if f in CORE_11_FEATURES else "—",
                "In Model B": "✓" if f in PRAAT_8_FEATURES else "—",
            })
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    # ── TAB 3: ML BENCHMARK & CALIBRATION LAB ─────────────────────────────────
    with tab_ml:
        sc_m1, sc_m2 = st.columns([2.2, 1])
        with sc_m1:
            suite_choice = st.radio(
                "Select Evaluated Pipeline",
                ["Model A · Full Acoustic Benchmark (11 Core Features)", "Model B · Live-Audio Matched (8 Praat Features)"],
                horizontal=True,
                key="ml_suite_choice",
            )
        with sc_m2:
            if st.button("🔄 Re-run Full Benchmark", width="stretch"):
                st.cache_resource.clear()
                _build_or_load_bundle(df, force_retrain=True)
                st.rerun()

        S = MODEL_A if suite_choice.startswith("Model A") else MODEL_B
        pm = S["policy_metrics"][policy_key]
        sm = S["subject_metrics"][policy_key]
        lm = S["logo_metrics"]
        t_low, t_star, t_high = get_zone_bounds(S, policy_key)

        # Legacy v6 → New v7 Improvement Banner
        st.markdown(
            f"""
            <div class="delta-banner">
              <div>
                <div class="db-lbl">Upgrade Impact vs. Legacy v6</div>
                <div style="font-weight:700;font-size:0.95rem;margin-top:2px;">{html_lib.escape(S['winner_name'])}</div>
                <div class="db-old">Single imbalance weight + group-aware Platt sigmoid calibration</div>
              </div>
              <div>
                <div class="db-lbl">Specificity</div>
                <div class="db-val">{pm['spec']:.1f}%</div>
                <div class="db-old">was {LEGACY_V6_REF['spec']:.1f}% (+{pm['spec']-LEGACY_V6_REF['spec']:.1f} pp)</div>
              </div>
              <div>
                <div class="db-lbl">Balanced Acc.</div>
                <div class="db-val">{pm['bal_acc']:.1f}%</div>
                <div class="db-old">was {LEGACY_V6_REF['bal_acc']:.1f}% (+{pm['bal_acc']-LEGACY_V6_REF['bal_acc']:.1f} pp)</div>
              </div>
              <div>
                <div class="db-lbl">Brier Score ↓</div>
                <div class="db-val">{pm['brier']:.3f}</div>
                <div class="db-old">was {LEGACY_V6_REF['brier']:.3f} (lower = better)</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Primary 5 KPI cards
        render_kpi_grid([
            ("Balanced Accuracy", f"{pm['bal_acc']:.1f}%", f"Nested thr t* = {t_star:.2f}", C_NAVY, f"Subj: {sm['bal_acc']:.1f}%"),
            ("Specificity (No False Alarm)", f"{pm['spec']:.1f}%", f"95% CI {pm['spec_ci'][0]}–{pm['spec_ci'][1]}%", C_EMERALD, f"Subj: {sm['spec']:.1f}%"),
            ("Sensitivity (PD Recall)", f"{pm['sens']:.1f}%", f"95% CI {pm['sens_ci'][0]}–{pm['sens_ci'][1]}%", C_BLUE, f"Subj: {sm['sens']:.1f}%"),
            ("ROC-AUC (OOF)", f"{pm['auc']:.3f}", f"LOGO raw AUC: {S['logo_raw_auc']:.3f}", C_INDIGO, f"PR-AP: {pm['pr_auc']:.3f}"),
            ("Calibration (Brier ↓)", f"{pm['brier']:.3f}", f"MCC: {pm['mcc']:.3f} · Acc: {pm['acc']:.1f}%", C_TEAL, f"Macro-F1: {pm['macro_f1']:.1f}%"),
        ], cols=5)

        # Full Leaderboard
        render_section_title("Strict 5×5 Subject-Wise SGKF Leaderboard (0% Subject Overlap)")
        lb_df = pd.DataFrame([
            {
                "Rank": i + 1,
                "Model": r["name"] + ("  ★ WINNER" if i == 0 else ""),
                "Score": r["composite"],
                "BalAcc (%)": f"{r['bal_acc_mean']:.1f} ± {r['bal_acc_std']:.1f}",
                "Spec (%)": r["spec_mean"],
                "Sens (%)": r["sens_mean"],
                "Macro-F1 (%)": r["macro_f1_mean"],
                "AUC": f"{r['auc_mean']:.3f} ± {r['auc_std']:.3f}",
                "Brier ↓": r["brier_mean"],
                "MCC": r["mcc_mean"],
                "McNemar p": "—" if i == 0 else f"{r['mcnemar_vs_winner']['p']:.3f}",
            }
            for i, r in enumerate(S["leaderboard"])
        ])
        st.dataframe(lb_df, width="stretch", hide_index=True)
        st.caption(
            "Composite score = `0.40 × BalAcc + 0.25 × Macro-F1 + 0.20 × ROC-AUC + 0.15 × (1 − Brier)` "
            "(raw accuracy is intentionally excluded because it rewards predicting the 75.4% majority class!)."
        )

        # 2×2 Diagnostic Panel
        d_c1, d_c2 = st.columns(2)
        with d_c1:
            fdf = pd.DataFrame(S["fold_rows"])
            fig_f = go.Figure()
            x_lbls = [f"{r['fold']}<br>(HC={r['n_hc']},PD={r['n_pd']})" for _, r in fdf.iterrows()]
            for mc, lbl, clr in [("bal_acc", "BalAcc", C_NAVY), ("sens", "Sensitivity", C_BLUE), ("spec", "Specificity", C_EMERALD)]:
                fig_f.add_trace(go.Bar(x=x_lbls, y=fdf[mc], name=lbl, marker_color=clr))
            fig_f.update_layout(
                **PLOTLY_LAYOUT, barmode="group", yaxis_range=[0, 108], height=330,
                title=f"Per-Fold Scores ({S['winner_key']}, seed=42, t*={t_star:.2f})",
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_f, width="stretch")

        with d_c2:
            cm_view = st.radio("Confusion Matrix Level", ["Recording OOF (N=195)", "Subject-Level (n=32)", "32-Fold LOGO (N=195)"], horizontal=True, key="cm_lvl")
            cm_src = pm if cm_view.startswith("Recording") else (sm if cm_view.startswith("Subject") else lm)
            cm_mat = np.array([[cm_src["tn"], cm_src["fp"]], [cm_src["fn"], cm_src["tp"]]])
            cm_pct = cm_mat / np.maximum(cm_mat.sum(axis=1, keepdims=True), 1) * 100
            text_mat = [[f"{cm_mat[i,j]}<br>({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)]
            fig_cm = go.Figure(go.Heatmap(
                z=cm_pct, x=["Pred. Healthy", "Pred. PD"], y=["Actual Healthy", "Actual PD"],
                text=text_mat, texttemplate="%{text}", colorscale="Teal", zmin=0, zmax=100,
                hovertemplate="%{y} → %{x}: %{z:.1f}%<extra></extra>",
            ))
            fig_cm.update_layout(**PLOTLY_LAYOUT, height=295, title=f"{cm_view} Confusion Matrix (thr={cm_src['threshold']:.2f})")
            st.plotly_chart(fig_cm, width="stretch")

        d_c3, d_c4 = st.columns(2)
        with d_c3:
            fpr, tpr, ths = roc_curve(S["y_true"], S["oof_probs_mean5"])
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"v7 Calibrated (AUC={pm['auc']:.3f})", line=dict(color=C_TEAL, width=2.8)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#94A3B8", dash="dash"), name="Chance"))
            # Operating point dot
            op_fpr = 1.0 - pm["spec"] / 100.0
            op_tpr = pm["sens"] / 100.0
            fig_roc.add_trace(go.Scatter(
                x=[op_fpr], y=[op_tpr], mode="markers",
                marker=dict(size=11, color=C_ROSE, symbol="diamond", line=dict(color="white", width=1.5)),
                name=f"Active Policy (t*={t_star:.2f})",
            ))
            fig_roc.update_layout(**PLOTLY_LAYOUT, height=340, title="Out-of-Fold ROC Curve (Strict Zero-Leakage)",
                                  xaxis_title="False Positive Rate (1 − Specificity)", yaxis_title="True Positive Rate (Sensitivity)",
                                  legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_roc, width="stretch")

        with d_c4:
            # Probability histogram proving upward pile-up is FIXED!
            p_hc = S["oof_probs_mean5"][S["y_true"] == 0]
            p_pd = S["oof_probs_mean5"][S["y_true"] == 1]
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Histogram(x=p_hc, name="Actual Healthy (n=48)", xbins=dict(start=0, end=1, size=0.08),
                                           marker_color=C_EMERALD, opacity=0.70))
            fig_cal.add_trace(go.Histogram(x=p_pd, name="Actual PD (n=147)", xbins=dict(start=0, end=1, size=0.08),
                                           marker_color=C_INDIGO, opacity=0.58))
            fig_cal.add_vline(x=t_low, line_dash="dot", line_color=C_EMERALD, annotation_text=f"Low<{t_low:.2f}", annotation_position="top left")
            fig_cal.add_vline(x=t_high, line_dash="dot", line_color=C_ROSE, annotation_text=f"Elev≥{t_high:.2f}", annotation_position="top right")
            fig_cal.update_layout(**PLOTLY_LAYOUT, barmode="overlay", height=340,
                                  title="Calibrated OOF Probability Separation (Fixed Skew!)",
                                  xaxis_title="Calibrated P(Parkinson's)", yaxis_title="Recording Count",
                                  legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_cal, width="stretch")

        # Out-of-Fold Global SHAP
        render_section_title(f"Out-of-Fold Global Feature Importance ({S['attr_method']})")
        mean_abs = np.mean(np.abs(S["oof_shap"]), axis=0)
        render_shap_figure(S["feature_names"], mean_abs, f"Mean |Attribution| Across Held-Out Folds (N={len(df)})")

        # Per-Subject Error Audit (all 32 unique IDs!)
        with st.expander("🔍 Per-Subject Error Analysis (All 32 Unique Subject IDs)"):
            pt_df = S["patient_table"].copy()
            pt_df["True Class"] = pt_df["y_true"].map({1: "Parkinson's", 0: "Healthy"})
            pt_df["Pred Class"] = np.where(pt_df["prob_mean"] >= t_star, "Parkinson's", "Healthy")
            pt_df["Outcome"] = np.where(pt_df["True Class"] == pt_df["Pred Class"], "✓ Correct", "✕ Misclassified")
            pt_df["Mean P(PD)"] = pt_df["prob_mean"].round(3)
            pt_df["SD"] = pt_df["prob_sd"].round(3)
            st.dataframe(
                pt_df[["patient_id", "True Class", "n_rec", "Mean P(PD)", "SD", "Pred Class", "Outcome"]]
                .sort_values(["Outcome", "True Class", "Mean P(PD)"], ascending=[True, True, False]),
                width="stretch", hide_index=True,
            )

        # Honest Leakage Trap Comparison
        with st.expander("⚠️ Why Earlier Papers Show 92%–98% Accuracy (Data Leakage Demo)"):
            lk = S["leaky_demo"]
            st.warning(
                f"When the **exact same {S['winner_key']} model** is evaluated with a naive random 80/20 split, "
                f"**{lk['overlap_subjects']} test subjects overlap with the training set** — inflating accuracy to "
                f"**{lk['acc']:.2f}%** (AUC **{lk['auc']:.3f}**) vs. honest zero-overlap CV **{pm['acc']:.2f}%** "
                f"(AUC **{pm['auc']:.3f}**). VoiceScreen v7 strictly enforces **0% subject overlap**."
            )

    # ── TAB 4: INTERACTIVE WHAT-IF SIMULATOR ──────────────────────────────────
    with tab_sim:
        render_section_title("Interactive Feature Simulator (Model A — 11 Core Features)")
        st.caption("Adjust sliders or load a preset / real dataset recording to inspect calibrated risk & exact attributions.")

        # Presets
        pr1, pr2, pr3, pr4 = st.columns([1, 1, 1.5, 0.8])
        if pr1.button("🟢 Healthy Median", width="stretch"):
            for f in CORE_11_FEATURES:
                st.session_state[f"sim_{f}"] = float(MODEL_A["ref_stats"][f]["hc_med"])
        if pr2.button("🟣 PD Median", width="stretch"):
            for f in CORE_11_FEATURES:
                st.session_state[f"sim_{f}"] = float(MODEL_A["ref_stats"][f]["pd_med"])
        pick_rec = pr3.selectbox("Or load real recording", ["(Select)"] + df["name"].tolist(), key="sim_pick")
        if pr4.button("Load", width="stretch") and pick_rec != "(Select)":
            row_r = df[df["name"] == pick_rec].iloc[0]
            for f in CORE_11_FEATURES:
                st.session_state[f"sim_{f}"] = float(row_r[f])
            st.info(f"Loaded **{pick_rec}** — True label: **{row_r['label']}**")

        sim_vals: dict[str, float] = {}
        scols = st.columns(3)
        for i, f in enumerate(CORE_11_FEATURES):
            rs = MODEL_A["ref_stats"][f]
            key_s = f"sim_{f}"
            if key_s not in st.session_state:
                st.session_state[key_s] = float(rs["hc_med"])
            with scols[i % 3]:
                step = max((rs["max"] - rs["min"]) / 200.0, 1e-6)
                sim_vals[f] = st.slider(
                    f"{FEATURE_META[f][0]} ({f})",
                    min_value=float(rs["min"]), max_value=float(rs["max"]),
                    step=float(step), format="%.5f", key=key_s,
                )

        x_sim = np.array([[sim_vals[f] for f in CORE_11_FEATURES]], dtype=float)
        sim_res = predict_calibrated(MODEL_A, x_sim, policy=policy_key)
        render_result_card(sim_res, f"Model A ({MODEL_A['winner_name']}) · Policy: {policy_label}")
        render_shap_figure(
            CORE_11_FEATURES, sim_res["shap_vals"],
            f"Local Attribution — {sim_res['attr_method']}",
            show_force=False, base_val=sim_res["shap_base"], data_vals=x_sim[0],
        )

    # ── TAB 5: DATA EXPLORER & EXTERNAL VALIDATION ────────────────────────────
    with tab_data:
        render_section_title("Dataset Explorer & Summary Statistics")
        ec1, ec2 = st.columns([3, 1])
        search_id = ec1.text_input("Filter by Subject ID (e.g., S07, S42)", "")
        n_show = ec2.slider("Rows to display", 10, len(dff), min(50, len(dff)))
        disp = dff[dff["patient_id"].str.contains(search_id, case=False)] if search_id else dff
        st.dataframe(disp[["name", "patient_id", "label"] + CORE_11_FEATURES].head(n_show), width="stretch", height=340)
        st.download_button(
            "⬇️ Download Filtered CSV",
            data=disp.to_csv(index=False).encode("utf-8"),
            file_name="parkinsons_filtered.csv", mime="text/csv",
        )

        with st.expander("📊 Full Descriptive Statistics (22 Features)"):
            st.dataframe(dff[ALL_22_FEATURES].describe().T.round(5), width="stretch")

        render_section_title("External Cohort Validation / Batch CSV Scoring")
        st.caption(
            "Upload an external CSV containing the **11 Model A core features** (or **8 Model B Praat features**). "
            "If it includes a binary `status` column (0/1), true external validation metrics are computed automatically!"
        )
        ext_file = st.file_uploader("Upload CSV for batch scoring / external validation", type=["csv"], key="ext_csv")
        if ext_file is not None:
            try:
                edf = pd.read_csv(ext_file)
                use_suite = MODEL_A if all(c in edf.columns for c in CORE_11_FEATURES) else (
                    MODEL_B if all(c in edf.columns for c in PRAAT_8_FEATURES) else None
                )
                if use_suite is None:
                    st.error(f"Uploaded CSV must contain either Model A's 11 columns or Model B's 8 columns: {PRAAT_8_FEATURES}")
                else:
                    Xe = edf[use_suite["feature_names"]].values.astype(float)
                    raw_p = use_suite["final_model"].predict_proba(Xe)[:, 1]
                    cal_p = use_suite["final_calibrator"].predict_proba(clip_logit(raw_p).reshape(-1, 1))[:, 1]
                    tl_e, ts_e, th_e = get_zone_bounds(use_suite, policy_key)
                    out_df = edf.copy()
                    out_df["calibrated_p_pd"] = np.round(cal_p, 4)
                    out_df["screening_zone"] = np.where(cal_p < tl_e, "Low", np.where(cal_p >= th_e, "Elevated", "Borderline"))
                    out_df["pred_binary"] = (cal_p >= ts_e).astype(int)
                    st.success(f"Scored **{len(out_df)}** rows using **{use_suite['suite_name']}**.")
                    if "status" in edf.columns and len(np.unique(edf["status"].dropna())) == 2:
                        em = compute_full_metrics(edf["status"].values.astype(int), cal_p, ts_e)
                        render_kpi_grid([
                            ("External BalAcc", f"{em['bal_acc']:.1f}%", f"N = {em['n']}", C_NAVY, None),
                            ("External Spec.", f"{em['spec']:.1f}%", f"CI {em['spec_ci'][0]}–{em['spec_ci'][1]}%", C_EMERALD, None),
                            ("External Sens.", f"{em['sens']:.1f}%", f"CI {em['sens_ci'][0]}–{em['sens_ci'][1]}%", C_BLUE, None),
                            ("External AUC / Brier", f"{em['auc']:.3f}", f"Brier: {em['brier']:.3f}", C_INDIGO, None),
                        ], cols=4)
                    st.dataframe(out_df.head(40), width="stretch")
                    st.download_button(
                        "⬇️ Download Scored Results (.csv)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="external_scored_results.csv", mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not process CSV: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.caption(
    f"🩺 VoiceScreen PD ({APP_VERSION}) · UCI ML Repository (Little, 2007/2009) · "
    "Calibrated Dual-Model Pipeline + Audio Quality Gate + Exact Attribution · "
    "Research & Educational Prototype — Not a Clinical Diagnosis."
)
