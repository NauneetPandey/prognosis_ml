"""
NidaanKosh data loader.

Reads parquet files, pivots from long format (one row per test) to wide format
(one row per patient), applies unit conversions, and returns a clean DataFrame.

NidaanKosh is CROSS-SECTIONAL. It cannot be used for outcome prediction.
Use for Phase 1 knowledge distillation only.
"""

import json
import logging
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd

from shared.unit_converter import convert_value, apply_range_filters

logger = logging.getLogger(__name__)

_ALIASES_PATH = Path(__file__).parent / "biomarker_aliases.json"
with open(_ALIASES_PATH) as f:
    _ALIASES = json.load(f)

# Build reverse maps: LOINC → canonical name, test_name (upper) → canonical name
_LOINC_TO_CANONICAL: Dict[str, str] = {}
_NAME_TO_CANONICAL: Dict[str, str] = {}
for canonical, meta in _ALIASES.items():
    if canonical.startswith("_"):
        continue
    loinc = meta.get("loinc")
    if loinc:
        _LOINC_TO_CANONICAL[loinc] = canonical
    for alias in meta.get("aliases", []):
        _NAME_TO_CANONICAL[alias.upper().strip()] = canonical


DATA_DIR = Path(__file__).parent.parent / "data" / "nidaankosh"
PARQUET_FILES = sorted(DATA_DIR.glob("*.parquet"))


def load_raw(files: Optional[list[Path]] = None) -> pd.DataFrame:
    """Load raw long-format NidaanKosh parquet files."""
    if files is None:
        files = PARQUET_FILES
    if not files:
        raise FileNotFoundError(f"No parquet files found in {DATA_DIR}")
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    logger.info("Loaded NidaanKosh: %d rows, %d unique patients", len(df), df["document_id"].nunique())
    return df


def _resolve_canonical(loinc: str, test_name: str) -> Optional[str]:
    """Map a single (loinc, test_name) pair to a canonical biomarker name."""
    if loinc and not pd.isna(loinc):
        result = _LOINC_TO_CANONICAL.get(str(loinc).strip())
        if result:
            return result
    if test_name and not pd.isna(test_name):
        result = _NAME_TO_CANONICAL.get(str(test_name).upper().strip())
        if result:
            return result
    return None


def _safe_float(v) -> Optional[float]:
    """Extract numeric value from potentially messy strings."""
    if pd.isna(v):
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        # Try to extract first number from string like "< 0.5" or "5.2 H"
        s = str(v).strip()
        import re
        m = re.search(r"[-+]?\d*\.?\d+", s)
        if m:
            return float(m.group())
        return None


def pivot_to_wide(
    df_long: pd.DataFrame,
    biomarkers: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Pivot long-format NidaanKosh to wide format.
    One row per patient (document_id), one column per biomarker.
    Unit conversion applied during pivot.

    Args:
        df_long: raw long-format DataFrame
        biomarkers: list of canonical biomarker names to include.
                    None = include all recognized biomarkers.

    Returns:
        Wide-format DataFrame with columns: document_id, age, gender, <biomarkers...>
    """
    # Filter to only recognized biomarkers
    def get_canonical(row):
        return _resolve_canonical(row["loinc"], row["test_name"])

    logger.info("Resolving canonical names for %d rows...", len(df_long))
    df_long = df_long.copy()
    df_long["canonical"] = df_long.apply(
        lambda r: _resolve_canonical(r["loinc"], r["test_name"]), axis=1
    )
    df_long = df_long[df_long["canonical"].notna()]

    if biomarkers is not None:
        df_long = df_long[df_long["canonical"].isin(biomarkers)]

    logger.info("Recognized %d rows covering %d biomarkers",
                len(df_long), df_long["canonical"].nunique())

    # Convert values
    df_long["value_numeric"] = df_long.apply(
        lambda r: _safe_float(r["value"]), axis=1
    )
    df_long["value_converted"] = df_long.apply(
        lambda r: convert_value(r["canonical"], r["value_numeric"], r.get("unit", "")),
        axis=1
    )

    # Per patient, take median of converted values (handles duplicates / multiple draws)
    df_long = df_long[df_long["value_converted"].notna()]
    wide = df_long.groupby(["document_id", "canonical"])["value_converted"].median().unstack("canonical")

    # Re-attach demographics (age, gender are constant per patient — take first)
    demo = df_long.groupby("document_id")[["age", "gender"]].first()
    wide = demo.join(wide)
    wide = wide.reset_index()

    # Apply range filters
    wide = apply_range_filters(wide)

    # Ensure column order: document_id, age, gender, then sorted biomarkers
    bio_cols = sorted([c for c in wide.columns if c not in ("document_id", "age", "gender")])
    wide = wide[["document_id", "age", "gender"] + bio_cols]

    logger.info("Pivot complete: %d patients, %d biomarker columns", len(wide), len(bio_cols))
    return wide


def load_wide(
    biomarkers: Optional[list[str]] = None,
    files: Optional[list[Path]] = None,
    cache_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    High-level loader: load NidaanKosh in wide format.
    Optionally cache result to avoid re-pivoting.

    Args:
        biomarkers: list of canonical names to include (None = all)
        files: parquet files to load (None = all in data/nidaankosh/)
        cache_path: if provided, read from cache if exists; write cache after pivot

    Returns:
        Wide-format DataFrame, ready for feature engineering.
    """
    if cache_path and Path(cache_path).exists():
        logger.info("Loading from cache: %s", cache_path)
        return pd.read_parquet(cache_path)

    df_long = load_raw(files)
    df_wide = pivot_to_wide(df_long, biomarkers=biomarkers)

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df_wide.to_parquet(cache_path, index=False)
        logger.info("Cached wide-format data to %s", cache_path)

    return df_wide


def data_quality_report(df_wide: pd.DataFrame) -> dict:
    """
    Generate a data quality report for the wide-format DataFrame.

    Returns:
        dict with keys: n_patients, n_columns, null_pct, value_ranges
    """
    bio_cols = [c for c in df_wide.columns if c not in ("document_id", "age", "gender")]

    null_pct = (df_wide[bio_cols].isna().mean() * 100).round(2).sort_values(ascending=False).to_dict()
    value_ranges = {}
    for col in bio_cols:
        s = df_wide[col].dropna()
        if len(s) > 0:
            value_ranges[col] = {
                "n": int(len(s)),
                "min": round(float(s.min()), 3),
                "p5": round(float(s.quantile(0.05)), 3),
                "median": round(float(s.median()), 3),
                "p95": round(float(s.quantile(0.95)), 3),
                "max": round(float(s.max()), 3),
            }

    return {
        "n_patients": len(df_wide),
        "n_biomarker_columns": len(bio_cols),
        "gender_distribution": df_wide["gender"].value_counts().to_dict(),
        "age_stats": {
            "mean": round(float(df_wide["age"].mean()), 1),
            "std": round(float(df_wide["age"].std()), 1),
            "min": round(float(df_wide["age"].min()), 1),
            "max": round(float(df_wide["age"].max()), 1),
        },
        "null_pct_per_column": null_pct,
        "value_ranges": value_ranges,
    }
