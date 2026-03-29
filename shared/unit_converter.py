from typing import Optional
"""
Unit conversion for NidaanKosh biomarker values.
Normalizes all values to canonical units before entering any model.

Sources:
  - Section H of PrognosAI master instruction
  - IFCC-NGSP Network (HbA1c IFCC→NGSP formula)
  - NABL India lab standards
"""

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_CONVERSIONS_PATH = Path(__file__).parent / "unit_conversions.json"
with open(_CONVERSIONS_PATH) as f:
    _CONVERSION_TABLE = json.load(f)


# ---------------------------------------------------------------------------
# Non-linear conversion formulas
# ---------------------------------------------------------------------------

def ifcc_to_ngsp(ifcc_mmol_mol: float) -> float:
    """
    Convert HbA1c from IFCC (mmol/mol) to NGSP (%).
    Formula: NGSP% = (IFCC_mmol_mol / 10.929) + 2.15
    Source: IFCC-NGSP Network consensus formula.
    """
    return (ifcc_mmol_mol / 10.929) + 2.15


# ---------------------------------------------------------------------------
# Per-value converter
# ---------------------------------------------------------------------------

def convert_glucose(value: float, unit: str) -> Optional[float]:
    """
    Convert glucose to mg/dL. Handles NidaanKosh mg/L bug.
    """
    if pd.isna(value):
        return None
    unit_l = str(unit).strip().lower().replace(" ", "").replace(".", "")
    # All mg/dL variants (including typos seen in NidaanKosh: 'mg/dl.', 'mg / dl', 'mgs/dl', 'mg%')
    mgdl_variants = {"mg/dl", "mgdl", "mg/dl)", "mgs/dl", "mg%", "mg/dl."}
    if unit_l in mgdl_variants or unit_l.startswith("mg/dl") or unit_l.startswith("mgdl"):
        if value > 1000:
            logger.debug("Glucose value %s looks like mg/L — dividing by 10", value)
            return value / 10.0
        return value
    elif unit_l in ("mg/l", "mgl"):
        return value / 10.0
    elif unit_l in ("mmol/l", "mmoll"):
        return value * 18.018
    elif unit_l in ("none", "", "g/dl", "g/dl)"):
        # Garbage units — use heuristic: glucose 30-800 mg/dL range
        if 30 <= value <= 800:
            return value
        return None
    else:
        logger.debug("Unknown glucose unit '%s', value=%s — returning raw", unit, value)
        return value


def convert_hba1c(value: float, unit: str) -> Optional[float]:
    """
    Convert HbA1c to NGSP %.
    Handles: % variants (already NGSP), mmol/mol (IFCC).
    """
    if pd.isna(value):
        return None
    unit_l = str(unit).strip().lower()

    # IFCC units
    ifcc_patterns = {"mmol/mol", "mmol/mol (ifcc)", "ifcc", "mol/mol",
                     "mmol/mol ifcc", "mmol/ mol"}
    if any(p in unit_l for p in ifcc_patterns):
        converted = ifcc_to_ngsp(value)
        logger.debug("HbA1c IFCC %.1f mmol/mol -> %.2f %%", value, converted)
        return converted

    # Heuristic: if unit is "%" but value > 20, likely mmol/mol
    if value > 20:
        logger.debug("HbA1c value %s > 20 with unit '%s' — treating as mmol/mol", value, unit)
        return ifcc_to_ngsp(value)

    return value  # already in %


def convert_creatinine(value: float, unit: str) -> Optional[float]:
    """Convert creatinine to mg/dL."""
    if pd.isna(value):
        return None
    unit_l = str(unit).strip().lower()
    if unit_l in ("umol/l", "µmol/l", "micromol/l"):
        return value / 88.42
    # Heuristic: creatinine > 50 in "mg/dL" is almost certainly µmol/L
    if value > 50 and unit_l in ("mg/dl", "mg/dl", ""):
        logger.debug("Creatinine value %s looks like µmol/L — dividing by 88.42", value)
        return value / 88.42
    return value


def convert_lipid(value: float, unit: str) -> Optional[float]:
    """Convert cholesterol/triglycerides to mg/dL (same factor 38.67 for TC/HDL/LDL, 88.57 for TG)."""
    if pd.isna(value):
        return None
    unit_l = str(unit).strip().lower()
    if unit_l in ("mmol/l", "mmol/l"):
        # Triglycerides use different factor — caller must pass correct factor
        return None  # handled in the biomarker-specific wrappers
    return value


def convert_cholesterol(value: float, unit: str) -> Optional[float]:
    """TC / HDL / LDL: mg/dL. Converts mmol/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("mmol/l",):
        return value * 38.67
    return value


def convert_triglycerides(value: float, unit: str) -> Optional[float]:
    """Triglycerides: mg/dL. Converts mmol/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("mmol/l",):
        return value * 88.57
    return value


def convert_bilirubin(value: float, unit: str) -> Optional[float]:
    """Bilirubin: mg/dL. Converts µmol/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("umol/l", "µmol/l"):
        return value / 17.1
    return value


def convert_albumin_protein(value: float, unit: str) -> Optional[float]:
    """Albumin / Total protein: g/dL. Converts g/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("g/l",):
        return value / 10.0
    return value


def convert_haemoglobin(value: float, unit: str) -> Optional[float]:
    """Haemoglobin: g/dL. Converts g/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("g/l",):
        return value / 10.0
    return value


def convert_uric_acid(value: float, unit: str) -> Optional[float]:
    """Uric acid: mg/dL. Converts µmol/L."""
    if pd.isna(value):
        return None
    if str(unit).strip().lower() in ("umol/l", "µmol/l"):
        return value / 59.48
    return value


def convert_platelets(value: float, unit: str) -> Optional[float]:
    """
    Platelets: canonical = thou/µL (= 10^3/µL).
    Handles % (plateletcrit — skip), fL (MPV — skip), absolute counts.
    """
    if pd.isna(value):
        return None
    unit_l = str(unit).strip().lower()
    # Skip non-count platelet measurements
    if unit_l in ("%", "fl", "pg", "fmol"):
        return None
    # Already in thou/µL or equivalent
    thou_patterns = ("10^3/ul", "10^3/ul", "thou/mm3", "thou/ul", "thou/mm³",
                     "thousands/ul", "thousand/ul", "x10^3/ul", "lakh/cumm",
                     "x 10^3/ul", "x 10 3 / ul", "10³/ul", "10^3 / ul",
                     "x 10 ³ / ul")
    if any(p in unit_l for p in thou_patterns):
        return value
    # Absolute count per mm³ or µL
    if unit_l in ("/cumm", "/mm3", "cells/mm3", "cells/µl", "/µl"):
        return value / 1000.0
    return value  # assume thou/µL if unrecognized


# ---------------------------------------------------------------------------
# Dispatch table: biomarker name -> converter function
# ---------------------------------------------------------------------------

CONVERTERS = {
    "glucose_fasting": convert_glucose,
    "hba1c": convert_hba1c,
    "creatinine": convert_creatinine,
    "total_cholesterol": convert_cholesterol,
    "hdl": convert_cholesterol,
    "ldl": convert_cholesterol,
    "ldl_calc": convert_cholesterol,
    "ldl_direct": convert_cholesterol,
    "non_hdl": convert_cholesterol,
    "vldl": convert_cholesterol,
    "triglycerides": convert_triglycerides,
    "bilirubin_total": convert_bilirubin,
    "bilirubin_direct": convert_bilirubin,
    "bilirubin_indirect": convert_bilirubin,
    "albumin": convert_albumin_protein,
    "protein_total": convert_albumin_protein,
    "haemoglobin": convert_haemoglobin,
    "uric_acid": convert_uric_acid,
    "platelets": convert_platelets,
    # Enzymes (U/L) and electrolytes (mEq/L) are already standard — identity
    "ast": lambda v, u: v if not pd.isna(v) else None,
    "alt": lambda v, u: v if not pd.isna(v) else None,
    "alp": lambda v, u: v if not pd.isna(v) else None,
    "ggt": lambda v, u: v if not pd.isna(v) else None,
    "sodium": lambda v, u: v if not pd.isna(v) else None,
    "potassium": lambda v, u: v if not pd.isna(v) else None,
    "chloride": lambda v, u: v if not pd.isna(v) else None,
}


def convert_value(biomarker: str, value: float, unit: str) -> Optional[float]:
    """
    Convert a single biomarker value to its canonical unit.

    Args:
        biomarker: canonical biomarker name (must be in CONVERTERS)
        value: raw numeric value
        unit: unit string from lab report

    Returns:
        Converted value in canonical unit, or None if unconvertible.
    """
    converter = CONVERTERS.get(biomarker)
    if converter is None:
        return value  # passthrough for unlisted biomarkers
    try:
        return converter(value, unit)
    except Exception as e:
        logger.warning("Conversion failed for %s=%s unit='%s': %s", biomarker, value, unit, e)
        return None


def apply_range_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    After conversion, set physiologically impossible values to NaN.
    These ranges are conservative — values outside are almost certainly errors.
    """
    filters = {
        "glucose_fasting": (30, 800),
        "hba1c": (3.0, 20.0),
        "creatinine": (0.3, 20.0),
        "total_cholesterol": (50, 800),
        "hdl": (5, 200),
        "ldl": (10, 600),
        "triglycerides": (20, 3000),
        "ast": (5, 5000),
        "alt": (5, 5000),
        "alp": (10, 3000),
        "ggt": (5, 3000),
        "albumin": (1.0, 6.0),
        "protein_total": (3.0, 12.0),
        "bilirubin_total": (0.0, 50.0),
        "haemoglobin": (3.0, 22.0),
        "platelets": (10, 1500),
        "uric_acid": (1.0, 20.0),
    }
    for col, (lo, hi) in filters.items():
        if col in df.columns:
            mask = (df[col] < lo) | (df[col] > hi)
            n = mask.sum()
            if n > 0:
                logger.info("Range filter: setting %d %s values to NaN (outside [%s, %s])", n, col, lo, hi)
            df.loc[mask, col] = np.nan
    return df
