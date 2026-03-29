from typing import Optional
"""
Clinical calculators for Liver Fibrosis risk — Phase 1 pseudo-label generation.

Implementations:
  1. FIB-4 Index (primary) — Sterling et al., Hepatology 2006
  2. APRI (secondary) — Wai et al., Hepatology 2003
  3. De Ritis ratio (supplementary) — AST/ALT

These calculators generate target labels for Phase 1 knowledge distillation.

Sources:
  - Sterling RK, Lissen E, Clumeck N, et al. "Development of a simple noninvasive index
    to predict significant fibrosis in patients with HIV/HCV coinfection."
    Hepatology. 2006;43(6):1317-1325. DOI: 10.1002/hep.21178
  - Wai CT, Greenson JK, Fontana RJ, et al. "A simple noninvasive index can predict
    both significant fibrosis and cirrhosis in patients with chronic hepatitis C."
    Hepatology. 2003;38(2):518-526. DOI: 10.1053/jhep.2003.50178
  - De Ritis F, Coltorti M, Giusti G. Lancet. 1957;2(6981):142.
"""

import logging
import math
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# FIB-4 thresholds (Sterling et al. 2006)
FIB4_LOW = 1.30    # NPV ~90% for advanced fibrosis
FIB4_HIGH = 2.67   # PPV ~80% for advanced fibrosis

# APRI thresholds (Wai et al. 2003)
APRI_LOW = 0.5
APRI_HIGH = 1.5
APRI_AST_ULN = 40.0  # U/L — standard upper limit of normal


# ---------------------------------------------------------------------------
# FIB-4 Index
# ---------------------------------------------------------------------------

def compute_fib4(
    age: float,
    ast: float,
    alt: float,
    platelet_count: float,
) -> Optional[float]:
    """
    FIB-4 Index = (age × AST) / (platelets × √ALT)

    Args:
        age: years
        ast: U/L
        alt: U/L
        platelet_count: thou/µL (= 10^9/L = thou/mm³)

    Returns:
        FIB-4 score (continuous, typically 0-10), or None if inputs invalid.

    Source:
        Sterling et al., Hepatology 2006. DOI: 10.1002/hep.21178
    """
    if any(pd.isna(x) for x in [age, ast, alt, platelet_count]):
        return None
    if alt <= 0 or platelet_count <= 0:
        return None

    try:
        return (age * ast) / (platelet_count * math.sqrt(alt))
    except (ValueError, ZeroDivisionError):
        return None


def classify_fib4(fib4_score: Optional[float], age: float = None) -> Optional[int]:
    """
    Classify FIB-4 score into risk category.

    Returns:
        0 = Low risk (FIB-4 < 1.30, NPV ~90%)
        1 = Indeterminate (1.30 ≤ FIB-4 ≤ 2.67)
        2 = High risk (FIB-4 > 2.67, PPV ~80%)
        None = Invalid/missing

    Note:
        FIB-4 is unreliable for age < 35 (overestimates) or age > 65 (underestimates).
        Flag these cases but still compute.
    """
    if fib4_score is None or pd.isna(fib4_score):
        return None

    if age is not None and not pd.isna(age):
        if age < 35:
            logger.debug("FIB-4 unreliable for age %.0f < 35 (high false positive rate)", age)
        elif age > 65:
            logger.debug("FIB-4 unreliable for age %.0f > 65 (high false positive rate)", age)

    if fib4_score < FIB4_LOW:
        return 0
    elif fib4_score <= FIB4_HIGH:
        return 1
    else:
        return 2


# ---------------------------------------------------------------------------
# APRI
# ---------------------------------------------------------------------------

def compute_apri(
    ast: float,
    platelet_count: float,
    ast_uln: float = APRI_AST_ULN,
) -> Optional[float]:
    """
    AST to Platelet Ratio Index = (AST / AST_ULN × 100) / platelets

    Args:
        ast: U/L
        platelet_count: thou/µL
        ast_uln: AST upper limit of normal (default 40 U/L)

    Returns:
        APRI score, or None if inputs invalid.

    Source:
        Wai et al., Hepatology 2003. DOI: 10.1053/jhep.2003.50178
    """
    if any(pd.isna(x) for x in [ast, platelet_count]):
        return None
    if platelet_count <= 0 or ast_uln <= 0:
        return None

    try:
        return (ast / ast_uln * 100) / platelet_count
    except ZeroDivisionError:
        return None


def classify_apri(apri_score: Optional[float]) -> Optional[int]:
    """
    Classify APRI score.

    Returns:
        0 = Low fibrosis (APRI < 0.5)
        1 = Indeterminate (0.5 ≤ APRI < 1.5)
        2 = Significant fibrosis (APRI ≥ 1.5)
        None = Invalid/missing
    """
    if apri_score is None or pd.isna(apri_score):
        return None
    if apri_score < APRI_LOW:
        return 0
    elif apri_score < APRI_HIGH:
        return 1
    else:
        return 2


# ---------------------------------------------------------------------------
# De Ritis Ratio
# ---------------------------------------------------------------------------

def compute_de_ritis_ratio(ast: float, alt: float) -> Optional[float]:
    """
    De Ritis ratio = AST / ALT.
    > 2.0 suggests alcoholic liver disease.
    0.8-2.0 common range.
    < 0.8 often NAFLD (ALT dominates).

    Source: De Ritis F, Coltorti M, Giusti G. Lancet. 1957;2(6981):142.
    """
    if pd.isna(ast) or pd.isna(alt) or alt <= 0:
        return None
    return ast / alt


# ---------------------------------------------------------------------------
# Vectorized label generation
# ---------------------------------------------------------------------------

def get_phase1_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Phase 1 pseudo-labels for the liver fibrosis model.

    Primary target: FIB-4 classification (0=low, 1=indeterminate, 2=high)
    Secondary: APRI classification
    Supplementary: De Ritis ratio

    Args:
        df: wide-format DataFrame with age, ast, alt, platelets columns

    Returns:
        df with added columns:
          'fib4_score' — raw FIB-4 score
          'fib4_class' — 0/1/2 classification (PRIMARY TARGET)
          'apri_score' — raw APRI score
          'apri_class' — 0/1/2 classification
          'de_ritis_ratio' — AST/ALT ratio
          'fib4_age_warning' — True if age outside reliable range
    """
    df = df.copy()

    required = ["age", "ast", "alt", "platelets"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for FIB-4: {missing}")

    # FIB-4
    df["fib4_score"] = df.apply(
        lambda r: compute_fib4(r["age"], r["ast"], r["alt"], r["platelets"]),
        axis=1
    )
    df["fib4_class"] = df.apply(
        lambda r: classify_fib4(r["fib4_score"], r["age"]),
        axis=1
    ).astype("Int64")

    # FIB-4 age reliability flag
    df["fib4_age_warning"] = (
        (df["age"] < 35) | (df["age"] > 65)
    ) & df["fib4_score"].notna()

    # APRI
    df["apri_score"] = df.apply(
        lambda r: compute_apri(r["ast"], r["platelets"]),
        axis=1
    )
    df["apri_class"] = df["apri_score"].apply(classify_apri).astype("Int64")

    # De Ritis
    if "ast" in df.columns and "alt" in df.columns:
        df["de_ritis_ratio"] = df.apply(
            lambda r: compute_de_ritis_ratio(r["ast"], r["alt"]),
            axis=1
        )

    # Log
    n_fib4 = df["fib4_class"].notna().sum()
    dist = df["fib4_class"].value_counts(dropna=True).to_dict()
    n_age_warn = df["fib4_age_warning"].sum()

    logger.info(
        "Phase 1 labels (FIB-4): %d patients labeled. Distribution: %s",
        n_fib4,
        {("low" if k == 0 else "indeterminate" if k == 1 else "high"): v
         for k, v in sorted(dist.items())}
    )
    if n_age_warn > 0:
        logger.warning(
            "⚠ %d patients have age outside FIB-4 reliable range (<35 or >65). "
            "Consider age-stratified analysis.",
            n_age_warn
        )

    return df
