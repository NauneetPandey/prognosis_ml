from typing import Optional
"""
Clinical calculators for Diabetes risk — Phase 1 pseudo-label generation.

Implementations:
  1. HbA1c/Fasting Glucose classification (ADA/ICMR thresholds)
  2. Indian Diabetes Risk Score (IDRS) — Mohan et al., JAPI 2005

These calculators generate the target labels for Phase 1 knowledge distillation.
In Phase 1 we are training the ML model to REPLICATE these calculators, not to
predict future outcomes.

Sources:
  - ADA Standards of Medical Care in Diabetes 2024. Diabetes Care 47(Suppl. 1):S1–S321.
  - ICMR Clinical Practice Guidelines for Diabetes, 2018.
  - Mohan V et al. "A simplified Indian Diabetes Risk Score for screening
    undetected diabetic subjects." JAPI 2005;53:759-763.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HbA1c / Fasting Glucose Classification (primary calculator)
# ---------------------------------------------------------------------------

def classify_diabetes_status(
    hba1c: Optional[float] = None,
    fasting_glucose: Optional[float] = None,
) -> Optional[int]:
    """
    Classify current diabetes status based on ADA/ICMR blood test criteria.

    Args:
        hba1c: HbA1c in % (NGSP). Must already be in canonical units.
        fasting_glucose: Fasting plasma glucose in mg/dL. Canonical units.

    Returns:
        0 = Normal
        1 = Pre-diabetes
        2 = Diabetes
        None = Insufficient data (both inputs are None/NaN)

    Sources:
        - ADA Standards 2024: HbA1c <5.7% normal, 5.7-6.4% prediabetes, ≥6.5% diabetes.
        - ADA Standards 2024: FPG <100 mg/dL normal, 100-125 prediabetes, ≥126 diabetes.
        - ICMR Guidelines 2018 align with ADA thresholds for Indian population.
    """
    hba1c_is_valid = hba1c is not None and not pd.isna(hba1c)
    fg_is_valid = fasting_glucose is not None and not pd.isna(fasting_glucose)

    if not hba1c_is_valid and not fg_is_valid:
        return None

    hba1c_class = None
    fg_class = None

    if hba1c_is_valid:
        if hba1c < 5.7:
            hba1c_class = 0
        elif hba1c <= 6.4:
            hba1c_class = 1
        else:
            hba1c_class = 2

    if fg_is_valid:
        if fasting_glucose < 100:
            fg_class = 0
        elif fasting_glucose <= 125:
            fg_class = 1
        else:
            fg_class = 2

    available = [c for c in [hba1c_class, fg_class] if c is not None]
    return max(available)  # worst case wins (more conservative)


def classify_diabetes_series(df: pd.DataFrame) -> pd.Series:
    """
    Vectorized wrapper for classify_diabetes_status().
    Applies to a DataFrame with 'hba1c' and/or 'glucose_fasting' columns.

    Returns:
        pd.Series with 0/1/2/NaN (NaN where both markers are missing)
    """
    hba1c_col = df.get("hba1c") if "hba1c" in df.columns else pd.Series([None] * len(df))
    fg_col = df.get("glucose_fasting") if "glucose_fasting" in df.columns else pd.Series([None] * len(df))

    labels = []
    for h, g in zip(hba1c_col, fg_col):
        h = None if pd.isna(h) else h
        g = None if pd.isna(g) else g
        labels.append(classify_diabetes_status(h, g))

    return pd.Series(labels, index=df.index, dtype="Int64")  # Int64 supports NA


# ---------------------------------------------------------------------------
# Indian Diabetes Risk Score (IDRS) — Mohan et al., JAPI 2005
# ---------------------------------------------------------------------------

def compute_idrs(
    age: float,
    waist_cm: float,
    gender: str,
    physical_activity: int,
    family_history_diabetes: int,
) -> Optional[int]:
    """
    Indian Diabetes Risk Score (IDRS).

    Args:
        age: age in years
        waist_cm: waist circumference in cm
        gender: 'male' or 'female'
        physical_activity: 0=vigorous, 1=moderate, 2=mild, 3=sedentary
        family_history_diabetes: 0=none, 1=one parent, 2=both parents

    Returns:
        IDRS score 0-100.
        Interpretation: <30 low, 30-50 moderate, ≥60 high risk.
        None if required inputs are missing.

    Source:
        Mohan V, Deepa R, Deepa M, Somannavar S, Datta M.
        "A simplified Indian Diabetes Risk Score for screening undetected diabetic subjects."
        J Assoc Physicians India. 2005;53:759-763.
        PMID: 16334673
    """
    if any(pd.isna(x) for x in [age, waist_cm] if x is not None):
        return None

    # Age component
    if age < 35:
        age_score = 0
    elif age <= 49:
        age_score = 20
    else:
        age_score = 30

    # Waist circumference (gender-specific cutoffs per IDRS paper)
    gender_l = str(gender).strip().lower()
    if gender_l in ("female", "f"):
        if waist_cm < 80:
            waist_score = 0
        elif waist_cm <= 89:
            waist_score = 10
        else:
            waist_score = 20
    else:  # male or unknown
        if waist_cm < 90:
            waist_score = 0
        elif waist_cm <= 99:
            waist_score = 10
        else:
            waist_score = 20

    # Physical activity (4-level: vigorous/moderate/mild/sedentary)
    activity_map = {0: 0, 1: 10, 2: 20, 3: 30}
    activity_score = activity_map.get(int(physical_activity), 20)

    # Family history
    family_map = {0: 0, 1: 10, 2: 20}
    family_score = family_map.get(int(family_history_diabetes), 0)

    return age_score + waist_score + activity_score + family_score


def classify_idrs(score: Optional[int]) -> Optional[int]:
    """
    Classify IDRS score into risk category.
    Returns: 0=low (<30), 1=moderate (30-50), 2=high (≥60)
    Note: scores 51-59 are indeterminate per original paper.
    """
    if score is None or pd.isna(score):
        return None
    if score < 30:
        return 0
    elif score <= 59:
        return 1
    else:
        return 2


# ---------------------------------------------------------------------------
# NidaanKosh constraint: IDRS not directly computable
# ---------------------------------------------------------------------------

def can_compute_idrs(df: pd.DataFrame) -> bool:
    """
    Check if IDRS can be computed from available columns.
    NidaanKosh does NOT have waist circumference, physical activity, or family history.
    Therefore IDRS CANNOT be computed from NidaanKosh alone.
    We use HbA1c/FG classification as the primary pseudo-label for Phase 1.
    """
    required = ["waist_cm", "physical_activity", "family_history_diabetes"]
    return all(c in df.columns for c in required)


def get_phase1_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Phase 1 pseudo-labels for the diabetes model.

    Primary: HbA1c/FG classification (deterministic from blood markers)
    Secondary: IDRS (only if questionnaire data available — NOT in NidaanKosh)

    Args:
        df: wide-format DataFrame with biomarker columns

    Returns:
        df with added columns:
          'diabetes_status' (0/1/2 from HbA1c/FG) — PRIMARY TARGET
          'diabetes_status_hba1c_only' — if only HbA1c available
          'diabetes_status_fg_only' — if only FG available
          'has_both_markers' — True if both HbA1c and FG present
    """
    df = df.copy()

    df["diabetes_status"] = classify_diabetes_series(df)

    # Marker availability flags
    df["has_hba1c"] = df["hba1c"].notna() if "hba1c" in df.columns else False
    df["has_glucose_fasting"] = df["glucose_fasting"].notna() if "glucose_fasting" in df.columns else False
    df["has_both_markers"] = df["has_hba1c"] & df["has_glucose_fasting"]

    # Single-marker labels for analysis
    if "hba1c" in df.columns:
        df["diabetes_status_hba1c_only"] = df["hba1c"].apply(
            lambda h: classify_diabetes_status(hba1c=h, fasting_glucose=None)
        )
    if "glucose_fasting" in df.columns:
        df["diabetes_status_fg_only"] = df["glucose_fasting"].apply(
            lambda g: classify_diabetes_status(hba1c=None, fasting_glucose=g)
        )

    # Log class distribution
    n_valid = df["diabetes_status"].notna().sum()
    dist = df["diabetes_status"].value_counts(dropna=True).to_dict()
    logger.info(
        "Phase 1 labels: %d patients labeled. Distribution: %s",
        n_valid,
        {("normal" if k == 0 else "pre-diabetes" if k == 1 else "diabetes"): v
         for k, v in sorted(dist.items())}
    )

    # WARNING: high diabetes prevalence in NidaanKosh is selection bias
    if 2 in dist and n_valid > 0:
        pct_diabetes = dist.get(2, 0) / n_valid * 100
        if pct_diabetes > 30:
            logger.warning(
                "⚠ High diabetes prevalence (%.1f%%) — likely selection bias. "
                "NidaanKosh patients are people who got tested, not the general population. "
                "Do NOT interpret this as population prevalence.",
                pct_diabetes
            )

    return df
