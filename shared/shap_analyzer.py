"""
SHAP analysis utilities for PrognosAI ML models.

Computes SHAP values and generates visualizations.
Dr. Priya (clinical reviewer) uses these outputs to validate that
the model is learning real biology, not data artifacts.
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("shap not installed — SHAP analysis will be skipped. Run: pip install shap")


def compute_shap_values(
    model,
    X: pd.DataFrame,
    model_type: str = "tree",
    max_samples: int = 2000,
) -> Optional["shap.Explanation"]:
    """
    Compute SHAP values for a fitted model.

    Args:
        model: fitted model (LightGBM, XGBoost, sklearn tree-based)
        X: feature DataFrame (same columns used for training)
        model_type: 'tree' for tree-based models, 'linear' for LR, 'kernel' for others
        max_samples: limit samples for speed (SHAP is O(n) for tree explainers)

    Returns:
        Tuple of (shap.Explanation, X_sampled) — X_sampled is the subset of X
        that was used to compute SHAP values (may differ from input X if sampled).
        Returns (None, None) if shap not installed.
    """
    if not SHAP_AVAILABLE:
        return None, None

    if len(X) > max_samples:
        logger.info("Sampling %d rows for SHAP (from %d)", max_samples, len(X))
        X = X.sample(max_samples, random_state=42)

    try:
        if model_type == "tree":
            explainer = shap.TreeExplainer(model)
        elif model_type == "linear":
            explainer = shap.LinearExplainer(model, X)
        else:
            explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X, 100))

        shap_values = explainer(X)
        logger.info("SHAP values computed. Shape: %s", shap_values.shape)
        return shap_values, X
    except Exception as e:
        logger.error("SHAP computation failed: %s", e)
        return None, None


def plot_shap_summary(
    shap_values,
    X: pd.DataFrame,
    class_idx: int = 1,
    max_display: int = 15,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """
    Beeswarm summary plot: feature importance + direction of effect.

    Args:
        shap_values: shap.Explanation from compute_shap_values()
        X: feature DataFrame
        class_idx: for multiclass, which class to show (1=positive/high risk)
        max_display: number of top features to show
        save_path: save figure here if provided

    Returns:
        matplotlib Figure
    """
    if not SHAP_AVAILABLE or shap_values is None:
        return None

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.sca(ax)

    # Handle multiclass SHAP (shap_values has shape [n, features, classes])
    sv = shap_values
    if hasattr(sv, "values") and sv.values.ndim == 3:
        import shap as shap_lib
        sv = shap_lib.Explanation(
            values=sv.values[:, :, class_idx],
            base_values=sv.base_values[:, class_idx] if sv.base_values.ndim > 1 else sv.base_values,
            data=sv.data,
            feature_names=sv.feature_names,
        )

    shap.summary_plot(sv, X, max_display=max_display, show=False)
    plt.title(f"SHAP Feature Importance (class={class_idx})")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("SHAP summary plot saved to %s", save_path)

    return fig


def plot_shap_bar(
    shap_values,
    X: pd.DataFrame,
    class_idx: int = 1,
    max_display: int = 15,
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """Global bar plot of mean |SHAP| values (feature importance)."""
    if not SHAP_AVAILABLE or shap_values is None:
        return None

    sv = shap_values
    if hasattr(sv, "values") and sv.values.ndim == 3:
        import shap as shap_lib
        sv = shap_lib.Explanation(
            values=sv.values[:, :, class_idx],
            base_values=sv.base_values[:, class_idx] if sv.base_values.ndim > 1 else sv.base_values,
            data=sv.data,
            feature_names=sv.feature_names,
        )

    fig, ax = plt.subplots(figsize=(9, 6))
    plt.sca(ax)
    shap.summary_plot(sv, X, plot_type="bar", max_display=max_display, show=False)
    plt.title(f"Mean |SHAP| Feature Importance (class={class_idx})")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("SHAP bar plot saved to %s", save_path)

    return fig


def get_top_features(
    shap_values,
    feature_names: List[str],
    n: int = 10,
    class_idx: int = 1,
) -> pd.DataFrame:
    """
    Return top N features by mean |SHAP| value as a DataFrame.
    Used by Dr. Priya for clinical plausibility review.
    """
    if not SHAP_AVAILABLE or shap_values is None:
        return pd.DataFrame()

    sv = shap_values
    if hasattr(sv, "values") and sv.values.ndim == 3:
        vals = sv.values[:, :, class_idx]
    elif hasattr(sv, "values"):
        vals = sv.values
    else:
        vals = sv

    mean_abs_shap = np.abs(vals).mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)

    df["rank"] = df.index + 1
    df["mean_abs_shap"] = df["mean_abs_shap"].round(4)
    return df


def clinical_plausibility_check(
    top_features: pd.DataFrame,
    disease: str,
) -> dict:
    """
    Flag clinical plausibility issues for Dr. Priya's review.
    Returns a dict with 'passed', 'warnings', 'flags'.
    """
    warnings = []
    flags = []

    expected_top_features = {
        "diabetes": {
            "required": ["hba1c", "glucose_fasting"],
            "expected": ["triglycerides", "hdl", "tg_hdl_ratio", "uric_acid", "alt", "ggt"],
            "suspicious": ["bilirubin_total", "sodium", "potassium", "chloride"],
        },
        "liver_fibrosis": {
            # fib4_score encodes (age * ast) / (platelets * sqrt(alt)) — if fib4_score is
            # in the top features, ast/alt/platelets will correctly have low marginal SHAP
            # because the model learns fib4 directly. Accept fib4_score as proxy for all three.
            "required": ["fib4_score"],
            "expected": ["apri_score", "ggt", "ast_alt_ratio", "albumin", "ast", "alt", "platelets"],
            "suspicious": ["haemoglobin", "hba1c", "tsh"],
        },
    }

    if disease not in expected_top_features:
        return {"passed": None, "warnings": ["Unknown disease"], "flags": []}

    rules = expected_top_features[disease]
    top_feature_names = top_features["feature"].tolist()[:5]  # check top 5

    # Check required features appear in top 10
    for req in rules["required"]:
        if req not in top_features["feature"].tolist():
            flags.append(f"REQUIRED feature '{req}' not in top features — possible data issue")

    # Warn if suspicious features appear in top 5
    for sus in rules["suspicious"]:
        if sus in top_feature_names:
            warnings.append(f"Unexpected feature '{sus}' in top 5 — review for confounding")

    passed = len(flags) == 0
    return {"passed": passed, "warnings": warnings, "flags": flags,
            "top_5_features": top_feature_names}
