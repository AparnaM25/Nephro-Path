"""Validate private manifests. Never commit real slide or patient identifiers."""
from pathlib import Path
import pandas as pd
import numpy as np

CLASS_NAMES = ("HKD", "DKD", "Non-CKD")
CLASS_MAP = dict(enumerate(CLASS_NAMES))


def feature_key(value):
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in str(path):
        raise ValueError("Slide paths must be relative to the feature root.")
    if path.suffix != ".npy":
        path = Path(str(path) + ".npy")
    return path.as_posix()


def read_manifest(path):
    df = pd.read_csv(path, dtype={"slide_id": str, "patient_id": str})
    if not {"slide_id", "label"}.issubset(df.columns) or df.empty:
        raise ValueError("CSV must contain nonempty slide_id and label columns.")
    if df.slide_id.isna().any() or df.label.isna().any():
        raise ValueError("Missing slide IDs or labels.")
    df["slide_id"] = df.slide_id.map(feature_key)
    labels = pd.to_numeric(df.label, errors="raise")
    if not labels.isin([0, 1, 2]).all():
        raise ValueError("Labels must be 0 (HKD), 1 (DKD) or 2 (Non-CKD).")
    df["label"] = labels.astype(int)
    if df.slide_id.duplicated().any():
        raise ValueError("Duplicate slide IDs within manifest.")
    if "patient_id" in df and (df.patient_id.isna().any() or (df.patient_id.str.strip() == "").any()):
        raise ValueError("patient_id must be populated for all rows when provided.")
    return df


def check_separation(train, test):
    if set(train.slide_id) & set(test.slide_id):
        raise ValueError("Training/development and test manifests overlap.")
    if ("patient_id" in train) != ("patient_id" in test):
        raise ValueError("Supply patient_id in both manifests or neither.")
    if "patient_id" in train:
        if set(train.patient_id) & set(test.patient_id):
            raise ValueError("Development and test have shared patients.")
    else:
        print("WARNING: no patient_id; only exact slide-path overlap was checked.")


def require_classes(df, minimum=1):
    counts = df.label.value_counts().reindex(range(3), fill_value=0)
    if (counts < minimum).any():
        raise ValueError(f"Each class needs at least {minimum} slides: {counts.to_dict()}")
