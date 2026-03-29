"""
Diabetes model evaluation — deep-dive analysis for a trained model.

Runs SHAP analysis, calibration curve, calculator agreement analysis,
and generates final_model_report.md.

Usage:
  python diseases/diabetes/evaluate.py --model models/diabetes_lgbm_phase1_<timestamp>.joblib
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.evaluator import (
    evaluate_classifier, plot_calibration_curve, plot_roc_curves,
    make_comparison_table, compare_model_vs_calculator
)
from shared.shap_analyzer import (
    compute_shap_values, plot_shap_summary, plot_shap_bar,
    get_top_features, clinical_plausibility_check
)
from diseases.diabetes.data_prep import load_diabetes_data, prepare_for_training, get_X_y
from diseases.diabetes.calculator import classify_diabetes_series

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_deep_dive(model_path: str):
    """
    Full evaluation suite for a trained diabetes model.
    Produces plots and final_model_report.md.
    """
    logger.info("Loading model from %s", model_path)
    payload = joblib.load(model_path)
    model = payload["model"]
    feature_cols = payload["feature_cols"]

    # Reload data and get held-out test set
    df = load_diabetes_data(use_cache=True)
    df_train, df_val, df_test, _ = prepare_for_training(df)

    X_test, y_test = get_X_y(df_test, feature_cols, "diabetes_status")
    y_prob = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

    # -------- Final metrics --------
    metrics = evaluate_classifier(y_test.values, y_prob, y_pred,
                                  label="Diabetes Model", n_classes=3)

    # -------- SHAP analysis --------
    logger.info("Computing SHAP values...")
    model_type = "tree" if "LightGBM" in type(model).__name__ or "Forest" in type(model).__name__ \
                          or "Boosting" in type(model).__name__ else "linear"
    shap_values = compute_shap_values(model, X_test, model_type=model_type)

    shap_bar_path = RESULTS_DIR / "shap_bar_diabetes.png"
    shap_summary_path = RESULTS_DIR / "shap_summary_diabetes.png"

    if shap_values is not None:
        plot_shap_bar(shap_values, X_test, class_idx=2, save_path=shap_bar_path)
        plot_shap_summary(shap_values, X_test, class_idx=2, save_path=shap_summary_path)

        top_features = get_top_features(shap_values, feature_cols, n=10, class_idx=2)
        plausibility = clinical_plausibility_check(top_features, "diabetes")

        logger.info("Top features by SHAP:\n%s", top_features.to_string())
        if plausibility["flags"]:
            logger.warning("Clinical plausibility FLAGS: %s", plausibility["flags"])
        if plausibility["warnings"]:
            logger.warning("Clinical plausibility WARNINGS: %s", plausibility["warnings"])
    else:
        top_features = pd.DataFrame()
        plausibility = {}

    # -------- Calibration --------
    cal_path = RESULTS_DIR / "calibration_diabetes.png"
    prob_diabetes = y_prob[:, 2]  # probability of class 2 (diabetes)
    binary_true = (y_test.values >= 2).astype(int)
    plot_calibration_curve(binary_true, prob_diabetes, "Diabetes Model", save_path=cal_path)

    # -------- Calculator agreement --------
    calc_labels = classify_diabetes_series(df_test).fillna(-1).astype(int)
    model_labels = pd.Series(y_pred, index=df_test.index)

    # Only compare on patients where calculator produced a label
    valid_mask = calc_labels >= 0
    agreement = compare_model_vs_calculator(
        y_test.values[valid_mask.values],
        model_labels.values[valid_mask.values],
        calc_labels.values[valid_mask.values],
    )
    logger.info("Calculator agreement: %.1f%%", agreement["agreement_rate"] * 100)

    # Model finds higher risk than calculator (potential discovery cases)
    model_higher = (model_labels > calc_labels) & valid_mask
    logger.info("Model predicts higher risk than calculator: %d cases", model_higher.sum())

    # -------- ROC curves --------
    roc_path = RESULTS_DIR / "roc_curves_diabetes.png"
    binary_y = (y_test.values > 0).astype(int)
    prob_abnormal = 1 - y_prob[:, 0]  # P(pre-diabetes or diabetes)
    plot_roc_curves(
        [metrics], binary_y,
        {"Diabetes Model (any risk)": prob_abnormal},
        save_path=roc_path,
    )

    # -------- Write report --------
    report_path = RESULTS_DIR / "final_model_report.md"
    _write_report(report_path, metrics, top_features, plausibility, agreement, model_path)

    print(f"\nDeep-dive complete. Reports saved to {RESULTS_DIR}/")
    return metrics, top_features, plausibility


def _write_report(
    path: Path,
    metrics: dict,
    top_features: pd.DataFrame,
    plausibility: dict,
    agreement: dict,
    model_path: str,
):
    lines = [
        "# Diabetes Model — Final Evaluation Report",
        "",
        f"**Model:** `{model_path}`",
        f"**Disease:** Diabetes (T2DM) | **Phase:** 1 (Knowledge Distillation)",
        f"**Dataset:** NidaanKosh (cross-sectional, Indian population)",
        "",
        "## Test Set Metrics",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| AUC-ROC | {metrics.get('auc_roc', 'N/A')} |",
        f"| AUC-PR | {metrics.get('auc_pr', 'N/A')} |",
        f"| Brier Score | {metrics.get('brier_score', 'N/A')} |",
        f"| F1 (macro) | {metrics.get('f1_macro', 'N/A')} |",
        f"| N (test) | {metrics.get('n_samples', 'N/A')} |",
        "",
        "## Calculator Agreement",
        "",
        f"- Agreement rate with HbA1c/FG calculator: **{agreement.get('agreement_rate', 'N/A'):.1%}**",
        f"- Model predicts HIGHER risk than calculator: {agreement.get('model_higher_than_calculator', 'N/A')} cases",
        f"- Calculator predicts HIGHER risk than model: {agreement.get('calculator_higher_than_model', 'N/A')} cases",
        "",
        "## Top SHAP Features (Class: Diabetes)",
        "",
    ]

    if not top_features.empty:
        lines.append("| Rank | Feature | Mean |SHAP| |")
        lines.append("|------|---------|------------|")
        for _, row in top_features.iterrows():
            lines.append(f"| {row['rank']} | {row['feature']} | {row['mean_abs_shap']} |")
    else:
        lines.append("*SHAP analysis not available (shap not installed)*")

    lines += [
        "",
        "## Clinical Plausibility (Dr. Priya Review)",
        "",
    ]

    if plausibility:
        passed = plausibility.get("passed")
        lines.append(f"**Status:** {'✓ PASSED' if passed else '✗ FLAGS RAISED'}")
        for flag in plausibility.get("flags", []):
            lines.append(f"- 🚨 FLAG: {flag}")
        for warn in plausibility.get("warnings", []):
            lines.append(f"- ⚠️ WARNING: {warn}")
        if not plausibility.get("flags") and not plausibility.get("warnings"):
            lines.append("- No clinical plausibility issues detected.")
    else:
        lines.append("*SHAP not available — clinical plausibility check skipped*")

    lines += [
        "",
        "## Notes",
        "",
        "- Phase 1 trains the model to REPLICATE the HbA1c/FG calculator, not predict future outcomes.",
        "- High apparent diabetes prevalence in NidaanKosh is selection bias (sick people get tested more).",
        "- AUC here measures how well the model replicates the calculator on withheld data.",
        "- Phase 2 (outcome prediction) requires longitudinal data — see config.json for requirements.",
        "",
        "*Generated by PrognosAI ML pipeline — diseases/diabetes/evaluate.py*",
    ]

    path.write_text("\n".join(lines))
    logger.info("Report written to %s", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .joblib model checkpoint")
    args = parser.parse_args()
    run_deep_dive(args.model)


if __name__ == "__main__":
    main()
