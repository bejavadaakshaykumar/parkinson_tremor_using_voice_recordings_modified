from __future__ import annotations
import os
import wave
import numpy as np
import parselmouth
from dataclasses import dataclass
from typing import List, Tuple, Dict
from pathlib import Path
from config import (
    MIN_DURATION, MAX_CLIPPING, MIN_RMS, MIN_VOICED, MIN_HNR,
    MAX_TAKES, MIN_PASSES_REQUIRED, TEMP_WAV_DIR, ALL_FEATURES,
)

@dataclass
class QualityCheck:
    passed: bool
    checks: List[Tuple[str, bool, str]]
    fail_reasons: List[str]

@dataclass
class AudioFeatureSet:
    features: Dict[str, float]
    quality: QualityCheck

def extract_features_from_wav(file_path: str | os.PathLike) -> AudioFeatureSet:
    """
    Extract 16 Praat-native features from a WAV file using parselmouth.
    Returns AudioFeatureSet with extracted features and quality check.
    """
    try:
        sound = parselmouth.Sound(str(file_path))
    except Exception as e:
        return AudioFeatureSet({}, QualityCheck(False, [("Sound load", False, str(e))], [str(e)]))

    # Duration check
    duration_sec = sound.duration
    if duration_sec < MIN_DURATION:
        return AudioFeatureSet({}, QualityCheck(False, [("Duration", False, f"Too short: {duration_sec:.2f}s < {MIN_DURATION}s")], []))

    # Clipping check - parselmouth normalizes to [-1, 1]
    values = sound.values[0]  # mono
    clipped_frac = np.mean(np.abs(values) > (1 - MAX_CLIPPING))  # >95% of samples at limit
    if clipped_frac > MAX_CLIPPING:
        return AudioFeatureSet({}, QualityCheck(False, [("Clipping", False, f"Clipping fraction {clipped_frac:.2%} > {MAX_CLIPPING:.2%}")], []))

    # RMS silence check
    rms = np.sqrt(np.mean(values**2))
    if rms < MIN_RMS:
        return AudioFeatureSet({}, QualityCheck(False, [("RMS", False, f"RMS too low: {rms:.2e}")], []))

    # Voiced fraction check
    pitch = sound.to_pitch(time_step=0.005, pitch_floor=75.0, pitch_ceiling=500.0)
    freqs = pitch.selected_array["frequency"]
    voiced_frames = len(freqs[freqs > 0])
    total_frames = len(freqs)
    voiced_frac = voiced_frames / total_frames if total_frames > 0 else 0.0
    if voiced_frac < MIN_VOICED:
        return AudioFeatureSet({}, QualityCheck(False, [("Voiced", False, f"Voiced fraction {voiced_frac:.2%} < {MIN_VOICED:.2%}")], []))

    # HNR check
    harmonicity = sound.to_harmonicity(0.01, 75.0, 0.1, 1.0)
    hnr_values = harmonicity.values
    hnr_values = hnr_values[hnr_values != -200]  # exclude unvoiced
    if len(hnr_values) == 0:
        hnr_mean = np.nan
    else:
        hnr_mean = np.mean(hnr_values)
    if np.isnan(hnr_mean) or hnr_mean < MIN_HNR:
        return AudioFeatureSet({}, QualityCheck(False, [("HNR", False, f"HNR too low: {hnr_mean:.1f} dB < {MIN_HNR}dB")], []))

    # Extract features
    try:
        # Pitch features
        pitch = sound.to_pitch(time_step=0.005, pitch_floor=75.0, pitch_ceiling=500.0)
        freqs = pitch.selected_array["frequency"]
        voiced = freqs[freqs > 0]
        if len(voiced) == 0:
            raise ValueError("No voiced frames found")
        f0_mean = float(voiced.mean())
        f0_max = float(voiced.max())
        f0_min = float(voiced.min())
        f0_range = f0_max - f0_min

        # Point process features
        pp = sound.to_point_process(75.0, 500.0)
        def get_jitter(method: str) -> float:
            return parselmouth.praat.call(pp, method, 0, 0, 0.0001, 0.02, 1.3)
        jitter_local = get_jitter("Get jitter (local)")
        jitter_rap = get_jitter("Get jitter (rap)")
        jitter_ppq5 = get_jitter("Get jitter (ppq5)")
        jitter_ddp = get_jitter("Get jitter (ddp)")

        # Shimmer features
        def get_shimmer(method: str) -> float:
            return parselmouth.praat.call([sound, pp], method, 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shimmer_local = get_shimmer("Get shimmer (local)")
        shimmer_apq3 = get_shimmer("Get shimmer (apq3)")
        shimmer_apq5 = get_shimmer("Get shimmer (apq5)")
        shimmer_apq11 = get_shimmer("Get shimmer (apq11)")
        shimmer_dda = get_shimmer("Get shimmer (dda)")

        # Harmonicity
        harmonicity = sound.to_harmonicity(0.01, 75.0, 0.1, 1.0)
        hnr_values = harmonicity.values
        hnr_values = hnr_values[hnr_values != -200]  # exclude unvoiced
        hnr_mean = np.mean(hnr_values) if len(hnr_values) > 0 else np.nan
        nhr = 10 ** (-hnr_mean / 10) if not np.isnan(hnr_mean) else np.nan

        # Jitter absolute
        jitter_abs = jitter_local / f0_mean if f0_mean > 0 else np.nan

        # Shimmer dB (approximate)
        shimmer_db = 20 * np.log10(shimmer_local) if shimmer_local > 0 else np.nan

        features = {
            "MDVP:Fo(Hz)": f0_mean,
            "MDVP:Fhi(Hz)": f0_max,
            "MDVP:Flo(Hz)": f0_min,
            "MDVP:Jitter(%)": jitter_local,
            "MDVP:Jitter(Abs)": jitter_abs,
            "MDVP:RAP": jitter_rap,
            "MDVP:PPQ": jitter_ppq5,
            "Jitter:DDP": jitter_ddp,
            "MDVP:Shimmer": shimmer_local,
            "MDVP:Shimmer(dB)": shimmer_db,
            "Shimmer:APQ3": shimmer_apq3,
            "Shimmer:APQ5": shimmer_apq5,
            "MDVP:APQ": shimmer_apq11,
            "Shimmer:DDA": shimmer_dda,
            "NHR": nhr,
            "HNR": hnr_mean,
        }

        quality = QualityCheck(True, [], [])
        return AudioFeatureSet(features, quality)

    except Exception as e:
        return AudioFeatureSet({}, QualityCheck(False, [("Extraction", False, str(e))], [str(e)]))

def evaluate_takes(take_paths: List[Path]) -> Tuple[Dict[str, AudioFeatureSet], QualityCheck]:
    """
    Evaluate multiple takes (recordings) and aggregate features.
    Returns dict mapping take name to feature set and overall quality check.
    """
    results = {}
    overall_quality = QualityCheck(True, [], [])

    for take_path in take_paths:
        fs = extract_features_from_wav(take_path)
        results[take_path.name] = fs
        overall_quality = QualityCheck(
            passed=overall_quality.passed and fs.quality.passed,
            checks=overall_quality.checks + fs.quality.checks,
            fail_reasons=list(set(overall_quality.fail_reasons + fs.fail_reasons))
        )

    return results, overall_quality

def aggregate_features(take_results: Dict[str, AudioFeatureSet]) -> Dict[str, float]:
    """
    Aggregate features across valid takes.
    Requires at least MIN_PASSES_REQUIRED passes.
    """
    valid_features = []
    pass_count = 0
    all_features = {feat: 0.0 for feat in ALL_FEATURES}

    for name, fs in take_results.items():
        if fs.quality.passed:
            valid_features.append(fs.features)
            pass_count += 1

    if pass_count < MIN_PASSES_REQUIRED:
        # Insufficient passes - return NaN or raise
        raise ValueError(f"Only {pass_count} valid takes out of {len(take_results)}; need {MIN_PASSES_REQUIRED}")

    # Simple mean aggregation over takes that actually reported each feature
    for feat in all_features:
        total = 0.0
        count = 0
        for fs in valid_features:
            if feat in fs.features:
                total += fs.features[feat]
                count += 1
        all_features[feat] = total / count if count > 0 else np.nan

    return all_features