from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from config import (
    BASE_DIR, DATA_PATH, RANDOM_STATE, N_JOBS,
    TARGET_COL, NAME_COL, PATIENT_COL, PATIENT_ID_PATTERN,
    FEATURES_MODEL_A, FEATURES_MODEL_B, ALL_FEATURES,
    N_OUTER_LOSO, N_REPEATS_SGKF, N_SPLITS_SGKF, INNER_CV_SPLITS,
    CALIBRATION_METHOD, WEIGHT_BALANCED_ACCURACY, WEIGHT_MACRO_F1,
    WEIGHT_ROC_AUC, WEIGHT_BRIER, WILSON_Z,
    ZONE_LOW_FACTOR, ZONE_ELEVATED_FACTOR,
    ARTIFACTS_DIR, MODEL_A_ARTIFACT, MODEL_B_ARTIFACT, METRICS_ARTIFACT,
)
from data_loader import load_data, get_patient_ids, get_features


def wilson_ci(successes: int, n: int, z: float = WILSON_Z) -> Tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = (z / (1 + z**2 / n)) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, center - half), min(1.0, center + half)


def _platform_n_jobs() -> int:
    """Force n_jobs=1 on Windows/Python 3.14+ to prevent loky deadlocks."""
    import sys
    if sys.platform.startswith("win") and sys.version_info >= (3, 14):
        return 1
    return max(1, N_JOBS)


def build_base_models():
    """Build the three base learners used in the stacking ensemble."""
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=3,
        l2_regularization=0.1, random_state=RANDOM_STATE,
    )
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE,
        n_jobs=_platform_n_jobs(),
    )
    svc = SVC(C=1.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE)
    return [("hgb", hgb), ("rf", rf), ("svc", svc)]


def build_stacking_model() -> StackingClassifier:
    """Stacking classifier: HGB + RF + SVC base learners, LogisticRegression meta."""
    base_learners = build_base_models()
    meta = LogisticRegression(solver="lbfgs", max_iter=1000)
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=meta,
        cv=INNER_CV_SPLITS,
        passthrough=False,
        n_jobs=_platform_n_jobs(),
    )


def _smote_k_neighbors(y: np.ndarray) -> int:
    """Safe k_neighbors for SMOTE given minority class size."""
    counts = np.bincount(y)
    minority = min(counts)
    k = min(5, max(1, minority - 1))
    return k


def _apply_smote(X: np.ndarray, y: np.ndarray):
    """Apply SMOTE with safe k_neighbors."""
    k = _smote_k_neighbors(y)
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
    return smote.fit_resample(X, y)


def _prepare_X(df: pd.DataFrame, features: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract feature matrix X, target y, and patient groups."""
    X = df[features].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=int)
    groups = df[PATIENT_COL].to_numpy()
    return X, y, groups


def _expected_recall_precision_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Compute recall, precision, macro F1 safely."""
    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return rec, prec, f1


def _metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute all reporting metrics at a given decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    rec, prec, f1 = _expected_recall_precision_f1(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    try:
        brier = brier_score_loss(y_true, y_prob)
    except ValueError:
        brier = float("nan")
    bacc = balanced_accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    mcc = matthews_corrcoef(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    return {
        "balanced_accuracy": bacc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "macro_f1": f1,
        "roc_auc": auc,
        "brier": brier,
        "mcc": mcc,
        "accuracy": acc,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if not np.any(mask):
            continue
        bin_conf = np.mean(y_prob[mask])
        bin_acc = np.mean(y_true[mask])
        bin_frac = np.sum(mask) / total
        ece += bin_frac * abs(bin_acc - bin_conf)
    return float(ece)


def _youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Youden's J statistic threshold: maximizes sensitivity + specificity - 1."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thr = 0.5
    best_j = -1.0
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        j = sens + spec - 1
        if j > best_j:
            best_j = j
            best_thr = thr
    return float(best_thr)


def _platt_calibrate(scores: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Platt sigmoid calibration: LogisticRegression on logit-scores."""
    eps = 1e-9
    scores = np.clip(scores, eps, 1 - eps)
    logits = np.log(scores / (1 - scores))
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(logits.reshape(-1, 1), y)
    return lr


def _apply_platt(lr: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    eps = 1e-9
    scores = np.clip(scores, eps, 1 - eps)
    logits = np.log(scores / (1 - scores))
    return lr.predict_proba(logits.reshape(-1, 1))[:, 1]


def _fit_inner_calibration(
    X_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
    base_model_builder, threshold_tuner: bool = True,
) -> Tuple[Any, LogisticRegression, float]:
    """
    Inner CV: group-disjoint out-of-fold predictions -> Platt calibration +
    optional Youden threshold tuning on inner-fold predictions.
    Returns (calibrated_base_pipeline, platt_model, threshold).
    """
    inner_cv = StratifiedGroupKFold(
        n_splits=INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    oof_probs = np.zeros(len(y_train))
    oof_preds_raw = np.zeros(len(y_train))

    base_template = base_model_builder()
    for train_idx, valid_idx in inner_cv.split(X_train, y_train, groups_train):
        X_tr, X_val = X_train[train_idx], X_train[valid_idx]
        y_tr, y_val = y_train[train_idx], y_train[valid_idx]
        # SMOTE only on inner training partition
        X_tr_sm, y_tr_sm = _apply_smote(X_tr, y_tr)
        base = clone(base_template)
        base.fit(X_tr_sm, y_tr_sm)
        oof_probs[valid_idx] = base.predict_proba(X_val)[:, 1]

    platt = _platt_calibrate(oof_probs, y_train)
    cal_probs = _apply_platt(platt, oof_probs)

    threshold = 0.5
    if threshold_tuner:
        threshold = _youden_threshold(y_train, cal_probs)

    # Refit base on full outer-train partition (with SMOTE) for final use
    X_tr_sm, y_tr_sm = _apply_smote(X_train, y_train)
    final_base = clone(base_template)
    final_base.fit(X_tr_sm, y_tr_sm)

    return final_base, platt, threshold


def _subject_level_aggregation(
    y_true_subject: np.ndarray, y_prob_subject: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Aggregate recording-level probabilities to subject level via mean."""
    y_pred = (y_prob_subject >= threshold).astype(int)
    rec, prec, f1 = _expected_recall_precision_f1(y_true_subject, y_pred)
    try:
        auc = roc_auc_score(y_true_subject, y_prob_subject)
    except ValueError:
        auc = float("nan")
    bacc = balanced_accuracy_score(y_true_subject, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true_subject, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    mcc = matthews_corrcoef(y_true_subject, y_pred)
    acc = accuracy_score(y_true_subject, y_pred)
    return {
        "balanced_accuracy": bacc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "macro_f1": f1,
        "roc_auc": auc,
        "mcc": mcc,
        "accuracy": acc,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def evaluate_subject_disjoint(
    df: pd.DataFrame, features: List[str], model_label: str = "Model"
) -> Dict[str, Any]:
    """
    Strict subject-disjoint out-of-fold evaluation.
    Uses Leave-One-Subject-Out (32 folds) plus Repeated StratifiedGroupKFold (5x5=25).
    All metrics computed on out-of-fold predictions only.
    """
    X, y, groups = _prepare_X(df, features)
    patients = sorted(get_patient_ids(df))
    patient_to_status = df.groupby(PATIENT_COL)[TARGET_COL].first().to_dict()

    # --- Leave-One-Subject-Out ---
    logo = LeaveOneGroupOut()
    loso_records = []
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        patient_left_out = groups[test_idx[0]]
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]

        base_model, platt, threshold = _fit_inner_calibration(
            X_train, y_train, groups_train, build_stacking_model, threshold_tuner=True
        )
        raw_test_prob = base_model.predict_proba(X_test)[:, 1]
        cal_test_prob = _apply_platt(platt, raw_test_prob)

        fold_metrics = _metrics_at_threshold(y_test, cal_test_prob, threshold)
        loso_records.append({
            "fold": f"LOSO-{fold_idx + 1}",
            "patient": patient_left_out,
            "threshold": threshold,
            "n_test": int(len(y_test)),
            "n_pd_test": int(np.sum(y_test == 1)),
            **fold_metrics,
        })

    # --- Repeated StratifiedGroupKFold ---
    sgkf_records = []
    for rep in range(N_REPEATS_SGKF):
        sgkf = StratifiedGroupKFold(
            n_splits=N_SPLITS_SGKF, shuffle=True, random_state=RANDOM_STATE + rep
        )
        for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            groups_train = groups[train_idx]

            base_model, platt, threshold = _fit_inner_calibration(
                X_train, y_train, groups_train, build_stacking_model, threshold_tuner=True
            )
            raw_test_prob = base_model.predict_proba(X_test)[:, 1]
            cal_test_prob = _apply_platt(platt, raw_test_prob)

            fold_metrics = _metrics_at_threshold(y_test, cal_test_prob, threshold)
            sgkf_records.append({
                "fold": f"SGKF-R{rep + 1}-F{fold_idx + 1}",
                "patients": ",".join(sorted(set(groups[test_idx]))),
                "threshold": threshold,
                "n_test": int(len(y_test)),
                "n_pd_test": int(np.sum(y_test == 1)),
                **fold_metrics,
            })

    # --- Aggregate recording-level OOF from LOSO ---
    oof_probs_all = []
    oof_y_all = []
    oof_thr_list = []
    logo = LeaveOneGroupOut()
    for train_idx, test_idx in logo.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        base_model, platt, threshold = _fit_inner_calibration(
            X_train, y_train, groups_train, build_stacking_model, threshold_tuner=True
        )
        raw_test_prob = base_model.predict_proba(X_test)[:, 1]
        cal_test_prob = _apply_platt(platt, raw_test_prob)
        oof_probs_all.append(cal_test_prob)
        oof_y_all.append(y_test)
        oof_thr_list.append(threshold)

    oof_probs = np.concatenate(oof_probs_all)
    oof_y = np.concatenate(oof_y_all)
    median_threshold = float(np.median(oof_thr_list))

    recording_metrics = _metrics_at_threshold(oof_y, oof_probs, median_threshold)
    recording_ece = _expected_calibration_error(oof_y, oof_probs)
    recording_metrics["ece"] = recording_ece

    # --- Subject-level aggregation ---
    df_oof = pd.DataFrame({
        "patient": groups,
        "y_true": oof_y,
        "y_prob": oof_probs,
    })
    subject_df = df_oof.groupby("patient").agg(
        y_true=("y_true", "first"),
        y_prob=("y_prob", "mean"),
    ).reset_index()
    subject_metrics = _subject_level_aggregation(
        subject_df["y_true"].to_numpy(), subject_df["y_prob"].to_numpy(), median_threshold
    )
    subject_ece = _expected_calibration_error(
        subject_df["y_true"].to_numpy(), subject_df["y_prob"].to_numpy()
    )
    subject_metrics["ece"] = subject_ece

    # Composite selection score (recording-level OOF)
    composite = (
        WEIGHT_BALANCED_ACCURACY * recording_metrics["balanced_accuracy"]
        + WEIGHT_MACRO_F1 * recording_metrics["macro_f1"]
        + WEIGHT_ROC_AUC * recording_metrics["roc_auc"]
        + WEIGHT_BRIER * (1.0 - recording_metrics["brier"])
    )

    return {
        "model_label": model_label,
        "features": features,
        "n_patients": int(len(patients)),
        "n_recordings": int(len(df)),
        "n_pd_recordings": int(np.sum(y == 1)),
        "n_healthy_recordings": int(np.sum(y == 0)),
        "patient_status": patient_to_status,
        "loso_records": loso_records,
        "sgkf_records": sgkf_records,
        "median_threshold": median_threshold,
        "recording_level": recording_metrics,
        "subject_level": subject_metrics,
        "composite_score": float(composite),
        "oof_probs": oof_probs.tolist(),
        "oof_y": oof_y.tolist(),
        "oof_patients": groups.tolist(),
    }


def train_final_model(
    df: pd.DataFrame, features: List[str], evaluation: Dict[str, Any]
) -> Dict[str, Any]:
    """Train final model on all data for production inference."""
    X, y, groups = _prepare_X(df, features)
    X_sm, y_sm = _apply_smote(X, y)
    base_model = build_stacking_model()
    base_model.fit(X_sm, y_sm)

    # Inner OOF for Platt calibration on full data
    inner_cv = StratifiedGroupKFold(
        n_splits=INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    oof_probs = np.zeros(len(y))
    for train_idx, valid_idx in inner_cv.split(X, y, groups):
        X_tr, X_val = X[train_idx], X[valid_idx]
        y_tr, y_val = y[train_idx], y[valid_idx]
        X_tr_sm, y_tr_sm = _apply_smote(X_tr, y_tr)
        base = clone(base_model)
        base.fit(X_tr_sm, y_tr_sm)
        oof_probs[valid_idx] = base.predict_proba(X_val)[:, 1]

    platt = _platt_calibrate(oof_probs, y)
    threshold = _youden_threshold(y, oof_probs)

    return {
        "base_model": base_model,
        "platt": platt,
        "threshold": float(threshold),
        "features": features,
        "oof_metrics": evaluation["recording_level"],
        "subject_metrics": evaluation["subject_level"],
    }


def _mcnemar_table(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, thr: float) -> Tuple[int, int]:
    """McNemar discordant pair counts b (model1 correct, model2 wrong) and c (vice versa)."""
    pred1 = (p1 >= thr).astype(int)
    pred2 = (p2 >= thr).astype(int)
    b = int(np.sum((pred1 == y_true) & (pred2 != y_true)))
    c = int(np.sum((pred1 != y_true) & (pred2 == y_true)))
    return b, c


def mcnemar_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, thr: float) -> Dict[str, float]:
    b, c = _mcnemar_table(y_true, p1, p2, thr)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / n
    p_value = stats.chi2.sf(chi2, 1)
    return {"b": b, "c": c, "chi2": float(chi2), "p_value": float(p_value)}


def run_full_benchmark() -> Dict[str, Any]:
    """Run Model A vs Model B benchmark and save artifacts."""
    df = load_data()
    results = {}

    for model_label, features in [("Model A (Full Benchmark)", FEATURES_MODEL_A),
                                   ("Model B (Live-Audio Matched)", FEATURES_MODEL_B)]:
        print(f"[ml_pipeline] Evaluating {model_label} ...")
        t0 = time.time()
        evaluation = evaluate_subject_disjoint(df, features, model_label)
        print(f"[ml_pipeline] {model_label} done in {time.time() - t0:.1f}s")
        results[model_label] = evaluation

    # Final production models
    final_models = {}
    for model_label, features in [("Model A (Full Benchmark)", FEATURES_MODEL_A),
                                   ("Model B (Live-Audio Matched)", FEATURES_MODEL_B)]:
        print(f"[ml_pipeline] Training final {model_label} ...")
        final_models[model_label] = train_final_model(df, features, results[model_label])

    # McNemar between A and B on recording-level OOF
    p1 = np.array(results["Model A (Full Benchmark)"]["oof_probs"])
    p2 = np.array(results["Model B (Live-Audio Matched)"]["oof_probs"])
    y_true = np.array(results["Model A (Full Benchmark)"]["oof_y"])
    thr_a = results["Model A (Full Benchmark)"]["median_threshold"]
    thr_b = results["Model B (Live-Audio Matched)"]["median_threshold"]
    # Use each model's own threshold for fairness
    pred1 = (p1 >= thr_a).astype(int)
    pred2 = (p2 >= thr_b).astype(int)
    b = int(np.sum((pred1 == y_true) & (pred2 != y_true)))
    c = int(np.sum((pred1 != y_true) & (pred2 == y_true)))
    n = b + c
    chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_val = stats.chi2.sf(chi2, 1) if n > 0 else 1.0
    mcnemar = {"b": b, "c": c, "chi2": float(chi2), "p_value": float(p_val)}

    # Save artifacts
    artifact_payload = {
        "timestamp": time.time(),
        "n_patients": int(df[PATIENT_COL].nunique()) if PATIENT_COL in df.columns else 32,
        "n_recordings": int(len(df)),
        "n_pd": int(np.sum(df[TARGET_COL] == 1)),
        "n_healthy": int(np.sum(df[TARGET_COL] == 0)),
        "model_a": {
            "threshold": results["Model A (Full Benchmark)"]["median_threshold"],
            "recording_level": results["Model A (Full Benchmark)"]["recording_level"],
            "subject_level": results["Model A (Full Benchmark)"]["subject_level"],
            "composite_score": results["Model A (Full Benchmark)"]["composite_score"],
            "features": FEATURES_MODEL_A,
        },
        "model_b": {
            "threshold": results["Model B (Live-Audio Matched)"]["median_threshold"],
            "recording_level": results["Model B (Live-Audio Matched)"]["recording_level"],
            "subject_level": results["Model B (Live-Audio Matched)"]["subject_level"],
            "composite_score": results["Model B (Live-Audio Matched)"]["composite_score"],
            "features": FEATURES_MODEL_B,
        },
        "mcnemar": mcnemar,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_ARTIFACT, "w") as f:
        json.dump(artifact_payload, f, indent=2, default=str)

    joblib.dump(final_models["Model A (Full Benchmark)"], MODEL_A_ARTIFACT)
    joblib.dump(final_models["Model B (Live-Audio Matched)"], MODEL_B_ARTIFACT)

    print("[ml_pipeline] Artifacts saved.")
    return artifact_payload


if __name__ == "__main__":
    run_full_benchmark()