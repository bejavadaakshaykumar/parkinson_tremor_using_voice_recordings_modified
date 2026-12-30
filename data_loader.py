from __future__ import annotations
import re
import pandas as pd
import numpy as np
from pathlib import Path
from config import (DATA_PATH, TARGET_COL, NAME_COL, PATIENT_COL, PATIENT_ID_PATTERN, FEATURES_MODEL_A, FEATURES_MODEL_B, ALL_FEATURES, NON_FEATURE_COLS)

class DatasetError(ValueError):
    pass

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return df.copy()

def validate(df: pd.DataFrame):
    if df.shape[1] < len(ALL_FEATURES) + len(NON_FEATURE_COLS):
        raise DatasetError("Missing required columns")
    if TARGET_COL not in df.columns:
        raise DatasetError(f"Target column {TARGET_COL} not found")
    if df[TARGET_COL].isin([0, 1]).sum() == 0:
        raise DatasetError("Status column must contain 0 and 1")
    # Check patient_id extraction
    df["patient"] = df[NAME_COL].astype(str).str.extract(PATIENT_ID_PATTERN)
    if df["patient"].isna().any():
        raise DatasetError("Patient ID pattern not found in name column")
    # Verify status values
    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise DatasetError("Status column must contain only 0 and 1")
    # Verify required feature columns exist
    missing = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        raise DatasetError(f"Missing feature columns: {missing}")

def get_patient_ids(df: pd.DataFrame) -> list[str]:
    return sorted(df["patient"].unique())

def recordings_per_patient(df: pd.DataFrame) -> dict[str, int]:
    return df.groupby("patient").size().to_dict()

def split_subjects(df: pd.DataFrame, test_patients: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[~df["patient"].isin(test_patients)].reset_index(drop=True)
    test = df[df["patient"].isin(test_patients)].reset_index(drop=True)
    return train, test

def get_features(df: pd.DataFrame, model: str = "A") -> list[str]:
    if model == "A":
        return FEATURES_MODEL_A
    elif model == "B":
        return FEATURES_MODEL_B
    else:
        return ALL_FEATURES

def get_non_features(df: pd.DataFrame) -> list[str]:
    return NON_FEATURE_COLS