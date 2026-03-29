from typing import List, Dict, Optional, Tuple
"""
Feature engineering for PrognosAI ML models.
Computes derived ratios and engineered features from canonical biomarker columns.

All inputs must already be in canonical units (apply unit_converter first).
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_tg_hdl_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Triglyceride / HDL ratio — proxy for insulin resistance.
    Indian cutoff: >3.0 associated with metabolic syndrome.
    Reference: Misra et al., JAPI 2009.
    """
    return (df["triglycerides"] / df["hdl"]).replace([np.inf, -np.inf], np.nan)


def compute_ast_alt_ratio(df: pd.DataFrame) -> pd.Series:
    """
    De Ritis ratio (AST/ALT).
    > 2.0 suggests alcoholic liver disease.
    < 1.0 common in NAFLD (ALT dominates).
    Reference: De Ritis et al., Lancet 1957; Corrigan et al., Liver Int 2016.
    """
    return (df["ast"] / df["alt"]).replace([np.inf, -np.inf], np.nan)


def compute_non_hdl(df: pd.DataFrame) -> pd.Series:
    """
    Non-HDL cholesterol = Total Cholesterol - HDL.
    Better predictor of CVD than LDL alone in Indian patients.
    Reference: ICMR-INDIAB, Mohan et al. 2016.
    """
    return df["total_cholesterol"] - df["hdl"]


def compute_fib4(df: pd.DataFrame) -> pd.Series:
    """
    FIB-4 Index = (age * AST) / (platelets * sqrt(ALT)).
    Reference: Sterling et al., Hepatology 2006. DOI: 10.1002/hep.21178
    Units: age (years), AST (U/L), platelets (thou/µL), ALT (U/L).
    Thresholds: <1.30 low risk, 1.30-2.67 indeterminate, >2.67 high risk.
    Note: unreliable for age <35 or >65.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        fib4 = (df["age"] * df["ast"]) / (df["platelets"] * np.sqrt(df["alt"]))
    return fib4.replace([np.inf, -np.inf], np.nan)


def compute_apri(df: pd.DataFrame, ast_uln: float = 40.0) -> pd.Series:
    """
    AST to Platelet Ratio Index = (AST / AST_ULN * 100) / platelets.
    Reference: Wai et al., Hepatology 2003. DOI: 10.1053/jhep.2003.50178
    ast_uln: AST upper limit of normal (typically 40 U/L).
    Thresholds: <0.5 low fibrosis, >1.5 significant fibrosis.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        apri = (df["ast"] / ast_uln * 100) / df["platelets"]
    return apri.replace([np.inf, -np.inf], np.nan)


def compute_bmi_proxy(df: pd.DataFrame) -> pd.Series:
    """
    NidaanKosh has no BMI/weight. TG/HDL ratio serves as a metabolic syndrome proxy.
    This is a placeholder for future BMI integration.
    """
    logger.warning("BMI not available in NidaanKosh — using TG/HDL ratio as metabolic syndrome proxy")
    return compute_tg_hdl_ratio(df)


def add_engineered_features(df: pd.DataFrame, disease: str = "diabetes") -> pd.DataFrame:
    """
    Add all relevant engineered features for a given disease.

    Args:
        df: wide-format DataFrame with canonical biomarker columns
        disease: 'diabetes' or 'liver_fibrosis'

    Returns:
        DataFrame with added engineered feature columns.
    """
    df = df.copy()

    # Shared features
    if "triglycerides" in df.columns and "hdl" in df.columns:
        df["tg_hdl_ratio"] = compute_tg_hdl_ratio(df)

    if "ast" in df.columns and "alt" in df.columns:
        df["ast_alt_ratio"] = compute_ast_alt_ratio(df)

    if disease == "diabetes":
        if "total_cholesterol" in df.columns and "hdl" in df.columns:
            df["non_hdl_calc"] = compute_non_hdl(df)

    elif disease == "liver_fibrosis":
        if all(c in df.columns for c in ["age", "ast", "alt", "platelets"]):
            df["fib4_score"] = compute_fib4(df)
        if all(c in df.columns for c in ["ast", "platelets"]):
            df["apri_score"] = compute_apri(df)

    logger.info("Engineered features added for disease=%s. New columns: %s",
                disease, [c for c in df.columns if c.endswith(("_ratio", "_score", "_calc"))])
    return df


def get_feature_list(disease: str, include_engineered: bool = True) -> List[str]:
    """
    Return the canonical feature list for a disease.

    Args:
        disease: 'diabetes' or 'liver_fibrosis'
        include_engineered: include derived ratio features

    Returns:
        Ordered list of feature column names.
    """
    if disease == "diabetes":
        base = [
            "glucose_fasting", "hba1c",
            "triglycerides", "hdl", "total_cholesterol", "ldl", "non_hdl",
            "uric_acid", "alt", "ast", "ggt",
            "creatinine", "haemoglobin",
        ]
        engineered = ["tg_hdl_ratio", "ast_alt_ratio", "non_hdl_calc"] if include_engineered else []

    elif disease == "liver_fibrosis":
        base = [
            "ast", "alt", "platelets",
            "ggt", "alp", "albumin", "bilirubin_total", "bilirubin_direct",
            "protein_total", "globulin", "ag_ratio",
            "glucose_fasting", "hba1c", "triglycerides", "hdl",
            "uric_acid", "creatinine",
        ]
        engineered = ["ast_alt_ratio", "fib4_score", "apri_score", "tg_hdl_ratio"] if include_engineered else []

    else:
        raise ValueError(f"Unknown disease: {disease}. Must be 'diabetes' or 'liver_fibrosis'")

    return base + engineered
