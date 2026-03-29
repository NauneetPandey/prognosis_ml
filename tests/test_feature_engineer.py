"""
Unit tests for shared/feature_engineer.py

Tests cover:
  - Individual ratio/index computations
  - Edge cases (zero denominators, NaN propagation)
  - add_engineered_features() for both diseases
  - get_feature_list() completeness
"""

import math
import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.feature_engineer import (
    compute_tg_hdl_ratio,
    compute_ast_alt_ratio,
    compute_non_hdl,
    compute_fib4,
    compute_apri,
    add_engineered_features,
    get_feature_list,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_df():
    """Minimal DataFrame covering all biomarker columns."""
    return pd.DataFrame({
        "age": [45.0, 52.0],
        "triglycerides": [200.0, 150.0],
        "hdl": [40.0, 50.0],
        "total_cholesterol": [220.0, 180.0],
        "ast": [60.0, 30.0],
        "alt": [40.0, 25.0],
        "platelets": [150.0, 200.0],
    })


# ---------------------------------------------------------------------------
# TG / HDL ratio
# ---------------------------------------------------------------------------

class TestTgHdlRatio:
    def test_basic(self, base_df):
        result = compute_tg_hdl_ratio(base_df)
        assert round(result.iloc[0], 4) == round(200.0 / 40.0, 4)
        assert round(result.iloc[1], 4) == round(150.0 / 50.0, 4)

    def test_zero_hdl_returns_nan(self):
        df = pd.DataFrame({"triglycerides": [200.0], "hdl": [0.0]})
        result = compute_tg_hdl_ratio(df)
        assert pd.isna(result.iloc[0])

    def test_nan_propagation(self):
        df = pd.DataFrame({"triglycerides": [np.nan], "hdl": [40.0]})
        result = compute_tg_hdl_ratio(df)
        assert pd.isna(result.iloc[0])

    def test_metabolic_syndrome_threshold(self):
        # Indian cutoff >3.0 (Misra et al. JAPI 2009)
        df = pd.DataFrame({"triglycerides": [180.0], "hdl": [35.0]})
        result = compute_tg_hdl_ratio(df)
        assert result.iloc[0] > 3.0


# ---------------------------------------------------------------------------
# AST / ALT ratio
# ---------------------------------------------------------------------------

class TestAstAltRatio:
    def test_basic(self, base_df):
        result = compute_ast_alt_ratio(base_df)
        assert round(result.iloc[0], 4) == round(60.0 / 40.0, 4)

    def test_zero_alt_returns_nan(self):
        df = pd.DataFrame({"ast": [60.0], "alt": [0.0]})
        result = compute_ast_alt_ratio(df)
        assert pd.isna(result.iloc[0])

    def test_alcoholic_pattern(self):
        # De Ritis > 2.0 suggests alcoholic liver disease
        df = pd.DataFrame({"ast": [120.0], "alt": [40.0]})
        result = compute_ast_alt_ratio(df)
        assert result.iloc[0] > 2.0

    def test_nafld_pattern(self):
        # De Ritis < 1.0 typical in NAFLD
        df = pd.DataFrame({"ast": [30.0], "alt": [60.0]})
        result = compute_ast_alt_ratio(df)
        assert result.iloc[0] < 1.0


# ---------------------------------------------------------------------------
# Non-HDL cholesterol
# ---------------------------------------------------------------------------

class TestNonHdl:
    def test_basic(self, base_df):
        result = compute_non_hdl(base_df)
        assert result.iloc[0] == 220.0 - 40.0
        assert result.iloc[1] == 180.0 - 50.0

    def test_nan_propagation(self):
        df = pd.DataFrame({"total_cholesterol": [220.0], "hdl": [np.nan]})
        result = compute_non_hdl(df)
        assert pd.isna(result.iloc[0])


# ---------------------------------------------------------------------------
# FIB-4 index
# ---------------------------------------------------------------------------

class TestFib4:
    def test_reference_calculation(self, base_df):
        # Row 0: age=45, ast=60, alt=40, platelets=150
        # FIB-4 = (45 * 60) / (150 * sqrt(40)) = 2700 / (150 * 6.3246) = 2700 / 948.68 ≈ 2.846
        result = compute_fib4(base_df)
        expected = (45 * 60) / (150 * math.sqrt(40))
        assert abs(result.iloc[0] - expected) < 0.001

    def test_high_risk_threshold(self):
        # FIB-4 > 2.67 = high risk (Sterling 2006)
        df = pd.DataFrame({"age": [55.0], "ast": [80.0], "alt": [30.0], "platelets": [100.0]})
        result = compute_fib4(df)
        assert result.iloc[0] > 2.67

    def test_low_risk_threshold(self):
        # FIB-4 < 1.30 = low risk
        df = pd.DataFrame({"age": [35.0], "ast": [25.0], "alt": [30.0], "platelets": [250.0]})
        result = compute_fib4(df)
        assert result.iloc[0] < 1.30

    def test_zero_platelets_returns_nan(self):
        df = pd.DataFrame({"age": [45.0], "ast": [60.0], "alt": [40.0], "platelets": [0.0]})
        result = compute_fib4(df)
        assert pd.isna(result.iloc[0])

    def test_zero_alt_returns_nan(self):
        df = pd.DataFrame({"age": [45.0], "ast": [60.0], "alt": [0.0], "platelets": [150.0]})
        result = compute_fib4(df)
        assert pd.isna(result.iloc[0])

    def test_nan_age_propagates(self):
        df = pd.DataFrame({"age": [np.nan], "ast": [60.0], "alt": [40.0], "platelets": [150.0]})
        result = compute_fib4(df)
        assert pd.isna(result.iloc[0])


# ---------------------------------------------------------------------------
# APRI index
# ---------------------------------------------------------------------------

class TestApri:
    def test_reference_calculation(self):
        # APRI = (AST / 40 * 100) / platelets = (60/40 * 100) / 150 = 150/150 = 1.0
        df = pd.DataFrame({"ast": [60.0], "platelets": [150.0]})
        result = compute_apri(df, ast_uln=40.0)
        assert abs(result.iloc[0] - 1.0) < 0.001

    def test_low_fibrosis_threshold(self):
        # APRI < 0.5 → low fibrosis
        df = pd.DataFrame({"ast": [20.0], "platelets": [200.0]})
        result = compute_apri(df, ast_uln=40.0)
        assert result.iloc[0] < 0.5

    def test_significant_fibrosis_threshold(self):
        # APRI > 1.5 → significant fibrosis
        df = pd.DataFrame({"ast": [120.0], "platelets": [100.0]})
        result = compute_apri(df, ast_uln=40.0)
        assert result.iloc[0] > 1.5

    def test_zero_platelets_returns_nan(self):
        df = pd.DataFrame({"ast": [60.0], "platelets": [0.0]})
        result = compute_apri(df)
        assert pd.isna(result.iloc[0])

    def test_custom_ast_uln(self):
        # With uln=35 instead of 40, APRI should be higher
        df = pd.DataFrame({"ast": [35.0], "platelets": [150.0]})
        apri_40 = compute_apri(df, ast_uln=40.0).iloc[0]
        apri_35 = compute_apri(df, ast_uln=35.0).iloc[0]
        assert apri_35 > apri_40


# ---------------------------------------------------------------------------
# add_engineered_features()
# ---------------------------------------------------------------------------

class TestAddEngineeredFeatures:
    def test_diabetes_adds_tg_hdl(self, base_df):
        # base_df has total_cholesterol, so non_hdl_calc WILL be computed
        result = add_engineered_features(base_df, disease="diabetes")
        assert "tg_hdl_ratio" in result.columns
        assert "ast_alt_ratio" in result.columns
        assert "non_hdl_calc" in result.columns
        assert len(result) == len(base_df)  # no rows dropped

    def test_diabetes_adds_non_hdl_when_cholesterol_present(self):
        df = pd.DataFrame({
            "triglycerides": [200.0], "hdl": [40.0],
            "total_cholesterol": [220.0], "ast": [60.0], "alt": [40.0],
        })
        result = add_engineered_features(df, disease="diabetes")
        assert "non_hdl_calc" in result.columns
        assert result["non_hdl_calc"].iloc[0] == 220.0 - 40.0

    def test_liver_adds_fib4_apri(self, base_df):
        result = add_engineered_features(base_df, disease="liver_fibrosis")
        assert "fib4_score" in result.columns
        assert "apri_score" in result.columns
        assert "tg_hdl_ratio" in result.columns
        assert "ast_alt_ratio" in result.columns

    def test_liver_skips_fib4_when_cols_missing(self):
        df = pd.DataFrame({"ast": [60.0], "alt": [40.0]})  # no age or platelets
        result = add_engineered_features(df, disease="liver_fibrosis")
        assert "fib4_score" not in result.columns

    def test_does_not_modify_original(self, base_df):
        original_cols = list(base_df.columns)
        add_engineered_features(base_df, disease="diabetes")
        assert list(base_df.columns) == original_cols

    def test_unknown_disease_raises(self):
        df = pd.DataFrame({"glucose_fasting": [90.0]})
        with pytest.raises(ValueError, match="Unknown disease"):
            # add_engineered_features itself doesn't raise — get_feature_list does
            get_feature_list("unknown_disease")


# ---------------------------------------------------------------------------
# get_feature_list()
# ---------------------------------------------------------------------------

class TestGetFeatureList:
    def test_diabetes_base(self):
        features = get_feature_list("diabetes", include_engineered=False)
        assert "hba1c" in features
        assert "glucose_fasting" in features
        assert "tg_hdl_ratio" not in features

    def test_diabetes_with_engineered(self):
        features = get_feature_list("diabetes", include_engineered=True)
        assert "tg_hdl_ratio" in features
        assert "ast_alt_ratio" in features
        assert "non_hdl_calc" in features

    def test_liver_base(self):
        features = get_feature_list("liver_fibrosis", include_engineered=False)
        assert "ast" in features
        assert "alt" in features
        assert "platelets" in features
        assert "fib4_score" not in features

    def test_liver_with_engineered(self):
        features = get_feature_list("liver_fibrosis", include_engineered=True)
        assert "fib4_score" in features
        assert "apri_score" in features

    def test_no_duplicates(self):
        for disease in ("diabetes", "liver_fibrosis"):
            features = get_feature_list(disease, include_engineered=True)
            assert len(features) == len(set(features)), f"Duplicate features in {disease}"

    def test_unknown_disease_raises(self):
        with pytest.raises(ValueError):
            get_feature_list("ckd")
