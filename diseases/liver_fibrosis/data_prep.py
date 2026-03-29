"""
Liver fibrosis disease-specific data preparation.

Loads NidaanKosh and optionally ILPD dataset,
generates Phase 1 FIB-4 pseudo-labels, performs train/val/test split.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.data_loader import load_wide
from shared.feature_engineer import add_engineered_features, get_feature_list
from diseases.liver_fibrosis.calculator import get_phase1_labels

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "nidaankosh" / "_wide_liver_cache.parquet"
ILPD_PATH = Path(__file__).parent.parent.parent / "data" / "external" / "ilpd.csv"


def load_liver_data(
    use_cache: bool = True,
    min_markers_required: int = 3,
) -> pd.DataFrame:
    """
    Load NidaanKosh with liver-relevant features, add engineered features,
    and generate Phase 1 FIB-4 pseudo-labels.

    Args:
        use_cache: use parquet cache for wide-format data
        min_markers_required: minimum non-null biomarker columns per patient

    Returns:
        Wide-format DataFrame with features, labels, and metadata.
    """
    all_features = get_feature_list("liver_fibrosis", include_engineered=False)
    # Ensure age is kept (FIB-4 requires it)
    df = load_wide(
        biomarkers=all_features,
        cache_path=CACHE_PATH if use_cache else None,
    )
    logger.info("Loaded %d patients from NidaanKosh", len(df))

    # Add engineered features (ast_alt_ratio, fib4_score, apri_score, tg_hdl_ratio)
    df = add_engineered_features(df, disease="liver_fibrosis")

    # Generate Phase 1 pseudo-labels
    df = get_phase1_labels(df)

    # Filter: require at least min_markers_required non-null features
    feature_cols = get_feature_list("liver_fibrosis", include_engineered=True)
    feature_cols = [c for c in feature_cols if c in df.columns]
    available_count = df[feature_cols].notna().sum(axis=1)
    before = len(df)
    df = df[available_count >= min_markers_required].copy()
    logger.info("Filtered to >= %d markers: %d -> %d", min_markers_required, before, len(df))

    return df


def load_ilpd() -> Optional[pd.DataFrame]:
    """
    Load Indian Liver Patient Dataset (ILPD) from UCI.
    583 Indian patients with liver disease label (1=disease, 0=no disease).

    Returns:
        DataFrame with canonical feature names and 'liver_disease' label,
        or None if file not found.
    """
    if not ILPD_PATH.exists():
        logger.warning(
            "ILPD dataset not found at %s. "
            "Download with: wget https://archive.ics.uci.edu/ml/machine-learning-databases/00225/"
            "'Indian%%20Liver%%20Patient%%20Dataset%%20(ILPD).csv' -O %s",
            ILPD_PATH, ILPD_PATH
        )
        return None

    # ILPD columns: age, gender, total_bilirubin, direct_bilirubin, alp, alt, ast,
    #               total_protein, albumin, ag_ratio, liver_disease
    df = pd.read_csv(ILPD_PATH, header=None, names=[
        "age", "gender", "bilirubin_total", "bilirubin_direct",
        "alp", "alt", "ast", "protein_total", "albumin", "ag_ratio", "liver_disease"
    ])

    # Gender: 'Male' -> 'male', 'Female' -> 'female'
    df["gender"] = df["gender"].str.lower().str.strip()

    # Target: 1=liver disease, 2=no liver disease in original — normalize to 0/1
    df["liver_disease"] = (df["liver_disease"] == 1).astype(int)

    # Add document_id for consistency
    df["document_id"] = [f"ilpd_{i}" for i in range(len(df))]

    # Handle missing values (ILPD has a few missing ag_ratio)
    df = df.dropna(subset=["age", "ast", "alt"])

    logger.info("ILPD loaded: %d records, %d liver disease positive (%.1f%%)",
                len(df), df["liver_disease"].sum(),
                df["liver_disease"].mean() * 100)

    return df


def prepare_for_training(
    df: pd.DataFrame,
    target_col: str = "fib4_class",
    drop_na_target: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Split liver fibrosis data into train/val/test.

    Args:
        df: output from load_liver_data()
        target_col: 'fib4_class' (Phase 1) or 'liver_disease' (ILPD)
        drop_na_target: remove rows with missing target
        random_state: for reproducibility

    Returns:
        (df_train, df_val, df_test, feature_cols)
    """
    if drop_na_target:
        before = len(df)
        df = df[df[target_col].notna()].copy()
        df[target_col] = df[target_col].astype(int)
        logger.info("Dropped %d rows with missing '%s'. Remaining: %d",
                    before - len(df), target_col, len(df))

    feature_cols = get_feature_list("liver_fibrosis", include_engineered=True)
    feature_cols = [c for c in feature_cols if c in df.columns]

    dist = df[target_col].value_counts().to_dict()
    logger.info("Target distribution: %s", dist)

    val_test_size = 1.0 - CONFIG["algorithm_comparison"]["split"]["train"]

    df_train, df_temp = train_test_split(
        df, test_size=val_test_size, random_state=random_state,
        stratify=df[target_col]
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.5, random_state=random_state,
        stratify=df_temp[target_col]
    )

    logger.info("Split: train=%d, val=%d, test=%d",
                len(df_train), len(df_val), len(df_test))

    return df_train, df_val, df_test, feature_cols


def get_X_y(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "fib4_class",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix X and label vector y."""
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()
    y = df[target_col].astype(int)
    return X, y
