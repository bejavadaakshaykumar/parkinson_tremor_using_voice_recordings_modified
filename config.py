from __future__ import annotations

from pathlib import Path
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "parkinsons_dataset.csv"

# --- Core dataset columns ---
TARGET_COL = "status"
NAME_COL = "name"
PATIENT_COL = "patient"
# Extracts subject id like 'phon_R01_S01' from recording names such as
# 'phon_R01_S01_ah_1.wav' or dataset name field 'phon_R01_S01'
PATIENT_ID_PATTERN = r"(phon_R\d+_S\d+)"

# --- Feature lists (train–serve parity: keys match dataset columns exactly) ---
FEATURES_MODEL_A = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]

FEATURES_MODEL_B = [
    # Praat-native live-audio features (no hardcoded medians; zero leakage)
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
]

ALL_FEATURES = list(dict.fromkeys(FEATURES_MODEL_A + FEATURES_MODEL_B))

NON_FEATURE_COLS = [NAME_COL, TARGET_COL, PATIENT_COL]

# --- Multi-take sustained-vowel protocol ---
MAX_TAKES = 3          # /a/ x 3 sustained vowels
MIN_PASSES_REQUIRED = 1  # minimum valid takes to aggregate

# --- Audio quality gate ---
MIN_DURATION = 1.0          # seconds
MAX_CLIPPING = 0.05         # fraction of samples at full scale
MIN_RMS = 0.01              # root-mean-square amplitude floor
MIN_VOICED = 0.2            # voiced fraction floor
MIN_HNR = 15.0              # harmonics-to-noise ratio floor (dB)

# --- Clinical three-zone risk thresholds (probability of PD) ---
ZONE_LOW_FACTOR = 0.30      # p < 0.30 -> Low Acoustic Risk
ZONE_ELEVATED_FACTOR = 0.70 # p >= 0.70 -> Elevated Acoustic Risk
# between -> Borderline–Inconclusive

LOW_RISK_THRESHOLD = ZONE_LOW_FACTOR
BORDERLINE_THRESHOLD = ZONE_ELEVATED_FACTOR
ELEVATED_RISK_THRESHOLD = ZONE_ELEVATED_FACTOR

# --- Cross-validation / evaluation ---
RANDOM_STATE = 42
N_JOBS = 1                      # Windows + Python 3.14 loky deadlock guard
TEST_SIZE = 0.2                 # retained for API compat; unused (subject-disjoint CV only)
N_OUTER_LOSO = 1                # Leave-One-Subject-Out (one fold per subject)
N_REPEATS_SGKF = 5              # Repeated StratifiedGroupKFold repeats
N_SPLITS_SGKF = 5               # folds per repeat (5 x 5 = 25 folds)
INNER_CV_SPLITS = 4             # inner CV for Platt calibration within outer train
CALIBRATION_METHOD = "platt"    # Platt sigmoid preferred over isotonic for small N

# --- Model selection composite score weights ---
WEIGHT_BALANCED_ACCURACY = 0.40
WEIGHT_MACRO_F1 = 0.25
WEIGHT_ROC_AUC = 0.20
WEIGHT_BRIER = 0.15

# --- Statistics ---
WILSON_Z = 1.96                 # 95% Wilson score interval

# --- Persistence ---
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_A_ARTIFACT = ARTIFACTS_DIR / "model_a.joblib"
MODEL_B_ARTIFACT = ARTIFACTS_DIR / "model_b.joblib"
METRICS_ARTIFACT = ARTIFACTS_DIR / "metrics.json"

# Report generation
REPORT_FILENAME = "parkinsons_report.docx"

# Security & privacy
TEMP_WAV_DIR = BASE_DIR / "temp_wav"
TEMP_WAV_DIR.mkdir(exist_ok=True)

# Ensure no global scalers - all scaling done per-fold
np.set_printoptions(suppress=True, linewidth=120)
