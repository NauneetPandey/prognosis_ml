"""
Liver fibrosis model evaluation — deep-dive and ILPD validation.
Mirrors diseases/diabetes/evaluate.py structure.

Usage:
  python diseases/liver_fibrosis/evaluate.py --model models/liver_fibrosis_lgbm_phase1_<ts>.joblib
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.evaluator import evaluate_classifier, plot_calibration_curve, plot_roc_curves, compare_model_vs_calculator
from shared.shap_analyzer import compute_shap_values, plot_shap_summary, plot_shap_bar, get_top_features, clinical_plausibility_check
from diseases.liver_fibrosis.data_prep import load_liver_data, load_ilpd, prepare_for_training, get_X_y
from diseases.liver_fibrosis.calculator import classify_fib4, compute_fib4

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_deep_dive(model_path: str):
    logger.info("Loading model from %s", model_path)
    payload = joblib.load(model_path)
    model = payload["model"]
    feature_cols = payload["feature_cols"]

    # Main NidaanKosh evaluation
    df = load_liver_data(use_cache=True)
    df_train, df_val, df_test, _ = prepare_for_training(df)
    X_test, y_test = get_X_y(df_test, feature_cols, "fib4_class")
    y_prob = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

    metrics = evaluate_classifier(y_test.values, y_prob, y_pred, label="Liver Model", n_classes=3)

    # SHAP
    model_type = "tree" if "LightGBM" in type(model).__name__ or "Forest" in type(model).__name__ \
                          or "Boosting" in type(model).__name__ else "linear"
    shap_values = compute_shap_values(model, X_test, model_type=model_type)

    if shap_values is not None:
        plot_shap_bar(shap_values, X_test, class_idx=2, save_path=RESULTS_DIR / "shap_bar_liver.png")
        plot_shap_summary(shap_values, X_test, class_idx=2, save_path=RESULTS_DIR / "shap_summary_liver.png")
        top_features = get_top_features(shap_values, feature_cols, n=10, class_idx=2)
        plausibility = clinical_plausibility_check(top_features, "liver_fibrosis")
        logger.info("Top features by SHAP:\n%s", top_features.to_string())
        if plausibility["flags"]:
            logger.warning("Clinical plausibility FLAGS: %s", plausibility["flags"])
    else:
        top_features = pd.DataFrame()
        plausibility = {}

    # Calibration (high-risk class)
    prob_high = y_prob[:, 2]
    binary_true = (y_test.values >= 2).astype(int)
    plot_calibration_curve(binary_true, prob_high, "Liver Model", save_path=RESULTS_DIR / "calibration_liver.png")

    # Calculator agreement
    fib4_calc_labels = df_test.apply(
        lambda r: classify_fib4(compute_fib4(r.get("age"), r.get("ast"), r.get("alt"), r.get("platelets")), r.get("age")),
        axis=1
    ).fillna(-1).astype(int)
    model_labels = pd.Series(y_pred, index=df_test.index)
    valid_mask = fib4_calc_labels >= 0
    agreement = compare_model_vs_calculator(
        y_test.values[valid_mask.values],
        model_labels.values[valid_mask.values],
        fib4_calc_labels.values[valid_mask.values],
    )
    logger.info("FIB-4 calculator agreement: %.1f%%", agreement["agreement_rate"] * 100)

    # ROC
    plot_roc_curves(
        [metrics], binary_true,
        {"Liver Model (high risk)": prob_high},
        save_path=RESULTS_DIR / "roc_curves_liver.png",
    )

    # ILPD validation (if available)
    ilpd_metrics = None
    ilpd_df = load_ilpd()
    if ilpd_df is not None:
        logger.info("Running ILPD validation...")
        ilpd_features = [c for c in feature_cols if c in ilpd_df.columns]
        if len(ilpd_features) >= 4:
            X_ilpd = ilpd_df[ilpd_features].copy()
            y_ilpd = ilpd_df["liver_disease"].astype(int)
            try:
                y_prob_ilpd = model.predict_proba(X_ilpd)
                y_pred_ilpd = model.predict(X_ilpd)
                ilpd_metrics = evaluate_classifier(
                    y_ilpd.values, y_prob_ilpd, y_pred_ilpd,
                    label="Liver Model on ILPD", n_classes=3
                )
                logger.info("ILPD: AUC=%.4f, F1=%.4f",
                            ilpd_metrics.get("auc_roc", 0), ilpd_metrics.get("f1_macro", 0))
            except Exception as e:
                logger.warning("ILPD evaluation failed: %s", e)
        else:
            logger.warning("Too few overlapping features for ILPD validation: %s", ilpd_features)

    # Write report
    _write_report(RESULTS_DIR / "final_model_report.md",
                  metrics, top_features, plausibility, agreement, ilpd_metrics, model_path)

    print(f"\nDeep-dive complete. Reports saved to {RESULTS_DIR}/")
    return metrics, top_features


def _write_report(path, metrics, top_features, plausibility, agreement, ilpd_metrics, model_path):
    lines = [
        "# Liver Fibrosis Model — Final Evaluation Report",
        "",
        f"**Model:** `{model_path}`",
        f"**Disease:** Liver Fibrosis (NAFLD/NASH) | **Phase:** 1 (Knowledge Distillation)",
        f"**Dataset:** NidaanKosh (cross-sectional, Indian population)",
        "",
        "## Test Set Metrics (NidaanKosh, FIB-4 target)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| AUC-ROC | {metrics.get('auc_roc', 'N/A')} |",
        f"| AUC-PR | {metrics.get('auc_pr', 'N/A')} |",
        f"| Brier Score | {metrics.get('brier_score', 'N/A')} |",
        f"| F1 (macro) | {metrics.get('f1_macro', 'N/A')} |",
        f"| N (test) | {metrics.get('n_samples', 'N/A')} |",
        "",
        "## FIB-4 Calculator Agreement",
        "",
        f"- Agreement rate: **{agreement.get('agreement_rate', 'N/A'):.1%}**",
        f"- Model predicts HIGHER risk: {agreement.get('model_higher_than_calculator', 'N/A')} cases",
        "",
        "## Top SHAP Features (Class: High Fibrosis Risk)",
        "",
    ]

    if not top_features.empty:
        lines += ["| Rank | Feature | Mean |SHAP| |",
                  "|------|---------|------------|"]
        for _, row in top_features.iterrows():
            lines.append(f"| {row['rank']} | {row['feature']} | {row['mean_abs_shap']} |")
    else:
        lines.append("*SHAP not available*")

    lines += ["", "## Clinical Plausibility", ""]
    if plausibility:
        passed = plausibility.get("passed")
        lines.append(f"**Status:** {'✓ PASSED' if passed else '✗ FLAGS RAISED'}")
        for f in plausibility.get("flags", []):
            lines.append(f"- 🚨 FLAG: {f}")
        for w in plausibility.get("warnings", []):
            lines.append(f"- ⚠️ WARNING: {w}")

    if ilpd_metrics:
        lines += [
            "",
            "## ILPD External Validation (Indian Liver Patient Dataset, n=583)",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| AUC-ROC | {ilpd_metrics.get('auc_roc', 'N/A')} |",
            f"| AUC-PR | {ilpd_metrics.get('auc_pr', 'N/A')} |",
            f"| F1 (macro) | {ilpd_metrics.get('f1_macro', 'N/A')} |",
            "",
            "*Note: ILPD label is broad 'liver disease' (not fibrosis staging). "
            "Class mismatch expected — treat as directional signal only.*",
        ]

    lines += [
        "",
        "## Notes",
        "",
        "- Phase 1 trains the model to REPLICATE FIB-4 calculator, not predict future outcomes.",
        "- FIB-4 is unreliable for age <35 and >65 — see fib4_age_warning column.",
        "- Phase 2 requires biopsy/Fibroscan-confirmed outcomes — see config.json.",
        "",
        "*Generated by PrognosAI ML pipeline — diseases/liver_fibrosis/evaluate.py*",
    ]

    path.write_text("\n".join(lines))
    logger.info("Report written to %s", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    run_deep_dive(args.model)


if __name__ == "__main__":
    main()
