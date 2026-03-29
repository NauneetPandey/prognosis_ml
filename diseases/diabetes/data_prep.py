"""
Diabetes disease-specific data preparation.

Loads NidaanKosh, selects diabetes features, generates Phase 1 labels,
performs train/val/test split, and prepares feature matrices for training.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Shared
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.data_loader import load_wide
from shared.feature_engineer import add_engineered_features, get_feature_list
from diseases.diabetes.calculator import get_phase1_labels

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "nidaankosh" / "_wide_diabetes_cache.parquet"


def load_diabetes_data(
    use_cache: bool = True,
    min_markers_required: int = 2,
) -> pd.DataFrame:
    """
    Load NidaanKosh, select diabetes-relevant features, add engineered features,
    and generate Phase 1 pseudo-labels.

    Args:
        use_cache: use parquet cache for wide-format data (speeds up repeated runs)
        min_markers_required: minimum number of non-null biomarker columns
                              required for a patient to be included

    Returns:
        DataFrame with features, labels, and metadata. Shape: (n_patients, n_cols)
    """
    # Load wide-format data
    all_features = get_feature_list("diabetes", include_engineered=False)
    # Add hba1c and glucose_fasting explicitly (they're both feature and label source)
    all_features = list(set(all_features + ["hba1c", "glucose_fasting"]))

    df = load_wide(
        biomarkers=all_features,
        cache_path=CACHE_PATH if use_cache else None,
    )
    logger.info("Loaded %d patients from NidaanKosh", len(df))

    # Add engineered features
    df = add_engineered_features(df, disease="diabetes")

    # Generate Phase 1 pseudo-labels
    df = get_phase1_labels(df)

    # Filter: require at least min_markers_required non-null features
    feature_cols = get_feature_list("diabetes", include_engineered=True)
    feature_cols = [c for c in feature_cols if c in df.columns]
    available_marker_count = df[feature_cols].notna().sum(axis=1)
    before = len(df)
    df = df[available_marker_count >= min_markers_required].copy()
    logger.info("Filtered to patients with >= %d markers: %d -> %d",
                min_markers_required, before, len(df))

    return df


def prepare_for_training(
    df: pd.DataFrame,
    target_col: str = "diabetes_status",
    drop_na_target: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Split data into train/val/test and return feature matrices.

    Args:
        df: output from load_diabetes_data()
        target_col: column to use as prediction target
        drop_na_target: remove rows where target is missing
        random_state: for reproducibility

    Returns:
        (df_train, df_val, df_test, feature_cols)
        Each DataFrame contains both features AND the target column.
    """
    if drop_na_target:
        before = len(df)
        df = df[df[target_col].notna()].copy()
        df[target_col] = df[target_col].astype(int)
        logger.info("Dropped %d rows with missing target '%s'. Remaining: %d",
                    before - len(df), target_col, len(df))

    feature_cols = get_feature_list("diabetes", include_engineered=True)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Class distribution
    dist = df[target_col].value_counts().to_dict()
    logger.info("Target distribution: %s", dist)

    # Stratified split: 70/15/15
    split_config = CONFIG["algorithm_comparison"]["split"]
    val_test_size = 1.0 - split_config["train"]  # 0.30

    df_train, df_temp = train_test_split(
        df, test_size=val_test_size, random_state=random_state,
        stratify=df[target_col]
    )
    # Split val and test equally from the 30%
    df_val, df_test = train_test_split(
        df_temp, test_size=0.5, random_state=random_state,
        stratify=df_temp[target_col]
    )

    logger.info(
        "Split: train=%d, val=%d, test=%d",
        len(df_train), len(df_val), len(df_test)
    )

    return df_train, df_val, df_test, feature_cols


def get_X_y(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "diabetes_status",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix X and label vector y from a split DataFrame."""
    # Only keep feature columns that exist
    available = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available)
    if missing:
        logger.debug("Features not available in this split: %s", missing)

    X = df[available].copy()
    y = df[target_col].astype(int)
    return X, y
