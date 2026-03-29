"""
Notebook 03 — Diabetes: Best Model Deep Dive
SHAP analysis, calibration, calculator agreement, report generation.
Run: python diseases/diabetes/notebooks/03_best_model_deep_dive.py
"""
import sys, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import glob, joblib

from diseases.diabetes.data_prep import load_diabetes_data, prepare_for_training, get_X_y
from diseases.diabetes.calculator import classify_diabetes_series
from shared.evaluator import evaluate_classifier, plot_calibration_curve, compare_model_vs_calculator, make_comparison_table
from shared.shap_analyzer import compute_shap_values, get_top_features, clinical_plausibility_check, plot_shap_bar, plot_shap_summary

RESULTS_DIR = PROJECT_ROOT / 'diseases' / 'diabetes' / 'results'
MODELS_DIR  = PROJECT_ROOT / 'diseases' / 'diabetes' / 'models'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=== Diabetes: Best Model Deep Dive ===\n")

# ── 1. Load best trained model ─────────────────────────────────────────────
model_files = sorted(glob.glob(str(MODELS_DIR / "*.joblib")))
if not model_files:
    print("No model found in models/. Run train.py first:\n  python diseases/diabetes/train.py")
    sys.exit(0)

model_path = model_files[-1]  # latest
payload = joblib.load(model_path)
model = payload['model']
feature_cols = payload['feature_cols']
print(f"Model loaded: {Path(model_path).name}")
print(f"Algorithm   : {payload.get('algorithm', 'unknown')}")
print(f"Features    : {len(feature_cols)}")

# ── 2. Reload test split ───────────────────────────────────────────────────
print("\nReloading held-out test set...")
df = load_diabetes_data(use_cache=True)
df_train, df_val, df_test, _ = prepare_for_training(df)
X_test, y_test = get_X_y(df_test, feature_cols, 'diabetes_status')
print(f"Test set: {len(X_test):,} patients")

y_prob = model.predict_proba(X_test)
y_pred = model.predict(X_test)

# ── 3. Final metrics table ─────────────────────────────────────────────────
metrics = evaluate_classifier(y_test.values, y_prob, y_pred,
                              label='Diabetes Best Model', n_classes=3)
print("\n=== FINAL TEST SET METRICS ===")
for k in ['auc_roc','auc_pr','brier_score','f1_macro']:
    print(f"  {k:20s}: {metrics.get(k, 'N/A')}")

# ── 4. SHAP analysis ───────────────────────────────────────────────────────
model_type = 'tree' if any(t in type(model).__name__
                            for t in ['LGBM','XGB','Forest','Boosting']) else 'linear'
print(f"\nComputing SHAP values (model_type={model_type})...")
shap_values, X_shap = compute_shap_values(model, X_test, model_type=model_type, max_samples=2000)

if shap_values is not None and X_shap is not None:
    plot_shap_bar(shap_values, X_shap, class_idx=2, max_display=15,
                  save_path=RESULTS_DIR / 'shap_bar_diabetes.png')
    plot_shap_summary(shap_values, X_shap, class_idx=2, max_display=15,
                      save_path=RESULTS_DIR / 'shap_summary_diabetes.png')
    top_features = get_top_features(shap_values, list(X_shap.columns), n=10, class_idx=2)
    plausibility = clinical_plausibility_check(top_features, 'diabetes')
    print("\nTop 10 features (class=diabetes, by mean |SHAP|):")
    print(top_features.to_string(index=False))
    print(f"\nClinical plausibility: {'PASSED' if plausibility['passed'] else 'FLAGS RAISED'}")
    for f in plausibility.get('flags', []): print(f"  FLAG: {f}")
    for w in plausibility.get('warnings', []): print(f"  WARN: {w}")
else:
    print("SHAP skipped — install shap: pip install shap")
    top_features, plausibility = pd.DataFrame(), {}

# ── 5. Calibration curve ───────────────────────────────────────────────────
prob_diabetes = y_prob[:, 2]
binary_true   = (y_test.values >= 2).astype(int)
plot_calibration_curve(binary_true, prob_diabetes, 'Diabetes Model',
                       save_path=RESULTS_DIR / 'calibration_diabetes.png')
print("\nCalibration curve saved.")

# ── 6. Calculator agreement ────────────────────────────────────────────────
calc_labels  = classify_diabetes_series(df_test).fillna(-1).astype(int)
model_labels = pd.Series(y_pred, index=df_test.index)
valid_mask   = calc_labels >= 0
agreement = compare_model_vs_calculator(
    y_test.values[valid_mask.values],
    model_labels.values[valid_mask.values],
    calc_labels.values[valid_mask.values],
)
print(f"\nCalculator agreement  : {agreement['agreement_rate']:.1%}")
print(f"Model > Calculator    : {agreement['model_higher_than_calculator']} cases")
print(f"Calculator > Model    : {agreement['calculator_higher_than_model']} cases")

# ── 7. Discovery cases ─────────────────────────────────────────────────────
discovery = df_test[
    (model_labels > calc_labels) & valid_mask & (calc_labels == 0)
].copy()
discovery['model_pred']       = model_labels[discovery.index]
discovery['calculator_label'] = calc_labels[discovery.index]
print(f"\nDiscovery cases (model says risk, calculator says normal): {len(discovery)}")
if len(discovery) > 0:
    show_cols = [c for c in ['age','gender','hba1c','glucose_fasting',
                              'tg_hdl_ratio','uric_acid','alt','ggt',
                              'model_pred','calculator_label'] if c in discovery.columns]
    print(discovery[show_cols].head(10).to_string())
    discovery[show_cols].head(50).to_csv(RESULTS_DIR / 'discovery_cases.csv', index=False)
    print("Saved: results/discovery_cases.csv")

# ── 8. Write report ────────────────────────────────────────────────────────
report_lines = [
    "# Diabetes Model — Final Evaluation Report",
    "",
    f"**Model:** `{Path(model_path).name}`",
    "**Disease:** Diabetes (T2DM) | **Phase:** 1 | **Dataset:** NidaanKosh",
    "",
    "## Test Set Metrics",
    "",
    "| Metric | Value |",
    "|--------|-------|",
]
for k in ['auc_roc','auc_pr','brier_score','f1_macro']:
    v = metrics.get(k, 'N/A')
    report_lines.append(f"| {k} | {v} |")
report_lines += [
    f"| N (test) | {metrics.get('n_samples','N/A')} |",
    "",
    "## Calculator Agreement",
    "",
    f"- Agreement with HbA1c/FG: **{agreement['agreement_rate']:.1%}**",
    f"- Model > Calculator (potential discovery): {agreement['model_higher_than_calculator']}",
    "",
    "## Top SHAP Features (Class=Diabetes)",
    "",
]
if not top_features.empty:
    report_lines += ["| Rank | Feature | Mean |SHAP| |",
                     "|------|---------|------------|"]
    for _, row in top_features.iterrows():
        report_lines.append(f"| {row['rank']} | {row['feature']} | {row['mean_abs_shap']} |")
else:
    report_lines.append("*SHAP not available — install shap*")

report_lines += ["",
    "## Clinical Plausibility (Dr. Priya)",
    "",
    f"**Status:** {'PASSED' if plausibility.get('passed') else 'FLAGS RAISED'}",
]
for f in plausibility.get('flags', []):   report_lines.append(f"- FLAG: {f}")
for w in plausibility.get('warnings', []): report_lines.append(f"- WARN: {w}")
report_lines += [
    "",
    "## Notes",
    "- Phase 1 = replicating HbA1c/FG calculator, not predicting future outcomes.",
    "- Selection bias in NidaanKosh inflates diabetes prevalence.",
    "",
    "*Generated by diseases/diabetes/notebooks/03_best_model_deep_dive.py*",
]

report_path = RESULTS_DIR / 'final_model_report.md'
report_path.write_text("\n".join(report_lines))
print(f"\nReport written: {report_path}")
print("\n=== Deep Dive Complete ===")
