"""
Unit tests for shared/unit_converter.py

Tests cover:
  - Glucose unit normalization (mg/dL, mmol/L, typos)
  - HbA1c IFCC → NGSP conversion
  - Platelet unit normalization (thou/µL vs /µL)
  - Physiological range filters
  - convert_value() dispatch
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.unit_converter import convert_value, apply_range_filters


# ---------------------------------------------------------------------------
# Glucose
# ---------------------------------------------------------------------------

class TestGlucoseConversion:
    def test_mgdl_passthrough(self):
        # Already in mg/dL — should return as-is
        result = convert_value("glucose_fasting", 90.0, "mg/dL")
        assert result == 90.0

    def test_mmol_to_mgdl(self):
        # 5.0 mmol/L * 18.016 = 90.08 mg/dL
        result = convert_value("glucose_fasting", 5.0, "mmol/L")
        assert result is not None
        assert abs(result - 90.08) < 0.5

    def test_null_unit_heuristic(self):
        # Value 90 — clearly mg/dL range
        result = convert_value("glucose_fasting", 90.0, "")
        assert result == 90.0

    def test_null_unit_ambiguous_low_value_returns_none(self):
        # Value 5.0 with no unit is < 30 (below mg/dL heuristic range)
        # and unit is empty — converter returns None (ambiguous, could be mmol/L but
        # NidaanKosh data policy is to discard rather than guess on ambiguous low values)
        result = convert_value("glucose_fasting", 5.0, "")
        assert result is None

    def test_typo_unit_mg_dl_space(self):
        result = convert_value("glucose_fasting", 100.0, "mg / dl")
        assert result == 100.0

    def test_none_value_returns_none(self):
        result = convert_value("glucose_fasting", None, "mg/dL")
        assert result is None

    def test_nan_value_returns_none(self):
        result = convert_value("glucose_fasting", np.nan, "mg/dL")
        assert result is None


# ---------------------------------------------------------------------------
# HbA1c
# ---------------------------------------------------------------------------

class TestHba1cConversion:
    def test_ngsp_percent_passthrough(self):
        # 7.0% NGSP — already correct
        result = convert_value("hba1c", 7.0, "%")
        assert result == 7.0

    def test_ifcc_mmol_mol_conversion(self):
        # 53 mmol/mol IFCC → (53 / 10.929) + 2.15 ≈ 7.0% NGSP
        result = convert_value("hba1c", 53.0, "mmol/mol")
        assert result is not None
        assert abs(result - 7.0) < 0.1

    def test_ifcc_range_heuristic(self):
        # Value 53 with no unit — in IFCC range (20–195), should convert
        result = convert_value("hba1c", 53.0, "")
        assert result is not None
        # Should be in NGSP range (4–14%)
        assert 4.0 < result < 14.0

    def test_ngsp_range_heuristic(self):
        # Value 7.0 with no unit — in NGSP range (4–14)
        result = convert_value("hba1c", 7.0, "")
        # Should return as % (passthrough)
        assert result == 7.0


# ---------------------------------------------------------------------------
# Platelets
# ---------------------------------------------------------------------------

class TestPlateletsConversion:
    def test_thou_per_ul_passthrough(self):
        result = convert_value("platelets", 200.0, "thou/µL")
        assert result == 200.0

    def test_per_ul_to_thou_per_ul(self):
        # 200,000 /µL → 200 thou/µL
        result = convert_value("platelets", 200000.0, "/µL")
        assert result is not None
        assert abs(result - 200.0) < 1.0

    def test_unrecognized_unit_passthrough(self):
        # Empty unit falls through to "assume thou/µL if unrecognized" — returns value as-is
        result = convert_value("platelets", 200.0, "")
        assert result == 200.0

    def test_absolute_count_per_mm3_converts(self):
        # /cumm (per cubic mm) = same as /µL → divide by 1000 to get thou/µL
        result = convert_value("platelets", 200000.0, "/cumm")
        assert result is not None
        assert abs(result - 200.0) < 1.0


# ---------------------------------------------------------------------------
# apply_range_filters()
# ---------------------------------------------------------------------------

class TestRangeFilters:
    def test_normal_values_pass_through(self):
        df = pd.DataFrame({
            "glucose_fasting": [90.0],
            "hba1c": [6.5],
            "ast": [35.0],
            "alt": [30.0],
            "platelets": [200.0],
        })
        result = apply_range_filters(df)
        assert result["glucose_fasting"].iloc[0] == 90.0
        assert result["hba1c"].iloc[0] == 6.5

    def test_impossible_glucose_becomes_nan(self):
        df = pd.DataFrame({"glucose_fasting": [2000.0]})  # > physiological max
        result = apply_range_filters(df)
        assert pd.isna(result["glucose_fasting"].iloc[0])

    def test_negative_value_becomes_nan(self):
        df = pd.DataFrame({"ast": [-5.0]})
        result = apply_range_filters(df)
        assert pd.isna(result["ast"].iloc[0])

    def test_non_biomarker_columns_untouched(self):
        df = pd.DataFrame({"document_id": ["abc"], "age": [45.0], "gender": ["M"]})
        result = apply_range_filters(df)
        assert result["document_id"].iloc[0] == "abc"
        assert result["age"].iloc[0] == 45.0
