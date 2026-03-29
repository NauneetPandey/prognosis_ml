"""
Notebook 03 — Liver Fibrosis: Best Model Deep Dive
SHAP, calibration, FIB-4 agreement, ILPD validation.
Run: python diseases/liver_fibrosis/notebooks/03_best_model_deep_dive.py
"""
import sys, json, warnings, glob
warnings.filterwarnings('ignore')
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

from diseases.liver_fibrosis.data_prep import load_liver_data, load_ilpd, prepare_for_training, get_X_y
from diseases.liver_fibrosis.calculator import compute_fib4, classify_fib4
from shared.evaluator import evaluate_classifier, plot_calibration_curve, compare_model_vs_calculator
from shared.shap_analyzer import compute_shap_values, get_top_features, clinical_plausibility_check, plot_shap_bar, plot_shap_summary

RESULTS_DIR = PROJECT_ROOT / 'diseases' / 'liver_fibrosis' / 'results'
MODELS_DIR  = PROJECT_ROOT / 'diseases' / 'liver_fibrosis' / 'models'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=== Liver Fibrosis: Best Model Deep Dive ===\n")

model_files = sorted(glob.glob(str(MODELS_DIR / "*.joblib")))
if not model_files:
    print("No model found. Run train.py first:\n  python diseases/liver_fibrosis/train.py")
    sys.exit(0)

model_path = model_files[-1]
payload = joblib.load(model_path)
model, feature_cols = payload['model'], payload['feature_cols']
print(f"Model: {Path(model_path).name}  |  Algorithm: {payload.get('algorithm')}")

df = load_liver_data(use_cache=True)
df_train, df_val, df_test, _ = prepare_for_training(df)
X_test, y_test = get_X_y(df_test, feature_cols, 'fib4_class')
y_prob = model.predict_proba(X_test)
y_pred = model.predict(X_test)

metrics = evaluate_classifier(y_test.values, y_prob, y_pred, label='Liver Best Model', n_classes=3)
print("\n=== FINAL TEST SET METRICS ===")
for k in ['auc_roc','auc_pr','brier_score','f1_macro']:
    print(f"  {k:20s}: {metrics.get(k,'N/A')}")

# SHAP
model_type = 'tree' if any(t in type(model).__name__ for t in ['LGBM','XGB','Forest','Boosting']) else 'linear'
shap_values, X_shap = compute_shap_values(model, X_test, model_type=model_type, max_samples=2000)
if shap_values is not None and X_shap is not None:
    plot_shap_bar(shap_values, X_shap, class_idx=2, save_path=RESULTS_DIR/'shap_bar_liver.png')
    plot_shap_summary(shap_values, X_shap, class_idx=2, save_path=RESULTS_DIR/'shap_summary_liver.png')
    top_features  = get_top_features(shap_values, feature_cols, n=10, class_idx=2)
    plausibility  = clinical_plausibility_check(top_features, 'liver_fibrosis')
    print("\nTop 10 features (high risk class):")
    print(top_features.to_string(index=False))
    print(f"Clinical plausibility: {'PASSED' if plausibility['passed'] else 'FLAGS RAISED'}")
    for f in plausibility.get('flags', []): print(f"  FLAG: {f}")
else:
    top_features, plausibility = pd.DataFrame(), {}

# Calibration
prob_high   = y_prob[:, 2]
binary_true = (y_test.values >= 2).astype(int)
plot_calibration_curve(binary_true, prob_high, 'Liver Model', save_path=RESULTS_DIR/'calibration_liver.png')

# FIB-4 agreement
fib4_calc = df_test.apply(
    lambda r: classify_fib4(compute_fib4(r.get('age'), r.get('ast'), r.get('alt'), r.get('platelets')), r.get('age')),
    axis=1
).fillna(-1).astype(int)
model_labels = pd.Series(y_pred, index=df_test.index)
valid_mask = fib4_calc >= 0
agreement = compare_model_vs_calculator(
    y_test.values[valid_mask.values],
    model_labels.values[valid_mask.values],
    fib4_calc.values[valid_mask.values],
)
print(f"\nFIB-4 agreement: {agreement['agreement_rate']:.1%}")

# ILPD external validation
ilpd_df = load_ilpd()
ilpd_metrics = None
if ilpd_df is not None:
    ilpd_feats = [c for c in feature_cols if c in ilpd_df.columns]
    print(f"\nILPD validation — overlapping features: {ilpd_feats}")
    if len(ilpd_feats) >= 4:
        try:
            X_ilpd = ilpd_df[ilpd_feats].fillna(ilpd_df[ilpd_feats].median())
            y_ilpd = ilpd_df['liver_disease'].astype(int)
            y_prob_ilpd = model.predict_proba(X_ilpd)
            y_pred_ilpd = model.predict(X_ilpd)
            ilpd_metrics = evaluate_classifier(y_ilpd.values, y_prob_ilpd, y_pred_ilpd,
                                               label='Liver on ILPD', n_classes=3)
            print(f"ILPD: AUC={ilpd_metrics.get('auc_roc','N/A')}  F1={ilpd_metrics.get('f1_macro','N/A')}")
            print("(Note: ILPD label='liver disease' ≠ fibrosis — directional only)")
        except Exception as e:
            print(f"ILPD eval failed: {e}")
    else:
        print("Not enough overlapping features for ILPD validation")

# Write report
lines = [
    "# Liver Fibrosis Model — Final Evaluation Report",
    f"**Model:** `{Path(model_path).name}`",
    "**Phase:** 1 | **Dataset:** NidaanKosh",
    "",
    "## Test Metrics",
    "| Metric | Value |",
    "|--------|-------|",
]
for k in ['auc_roc','auc_pr','brier_score','f1_macro','n_samples']:
    lines.append(f"| {k} | {metrics.get(k,'N/A')} |")

lines += ["", "## FIB-4 Agreement",
          f"- Agreement: **{agreement['agreement_rate']:.1%}**",
          f"- Model > FIB-4: {agreement['model_higher_than_calculator']}",
          "", "## Top SHAP Features (high-risk class)", ""]
if not top_features.empty:
    lines += ["| Rank | Feature | Mean |SHAP| |", "|------|---------|------------|"]
    for _, row in top_features.iterrows():
        lines.append(f"| {row['rank']} | {row['feature']} | {row['mean_abs_shap']} |")

if ilpd_metrics:
    lines += ["", "## ILPD External Validation (n=583)",
              "| Metric | Value |", "|--------|-------|"]
    for k in ['auc_roc','f1_macro']:
        lines.append(f"| {k} | {ilpd_metrics.get(k,'N/A')} |")
    lines.append("*Label mismatch: ILPD='liver disease' ≠ fibrosis staging*")

lines += ["", "*Generated by diseases/liver_fibrosis/notebooks/03_best_model_deep_dive.py*"]
(RESULTS_DIR / 'final_model_report.md').write_text("\n".join(lines))
print(f"\nReport: {RESULTS_DIR}/final_model_report.md")
print("=== Deep Dive Complete ===")
