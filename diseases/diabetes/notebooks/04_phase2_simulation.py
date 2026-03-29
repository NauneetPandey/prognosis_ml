"""
Notebook 04 — Diabetes: Phase 2 Simulation
Simulates what happens when real longitudinal outcome data becomes available.
Uses synthetic transitions from NidaanKosh pre-diabetes patients.

IMPORTANT: This is a SIMULATION only.
Real Phase 2 needs ICMR-INDIAB longitudinal data (pending MoU).

Run: python diseases/diabetes/notebooks/04_phase2_simulation.py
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold

from diseases.diabetes.data_prep import load_diabetes_data, prepare_for_training, get_X_y
from shared.feature_engineer import get_feature_list

RESULTS_DIR = PROJECT_ROOT / 'diseases' / 'diabetes' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

print("=== Diabetes Phase 2 Simulation ===\n")
print("Simulates alpha-weighted loss as N real outcomes accumulates.")
print("Source for conversion rates: Anjana RM et al., Diabetologia 2015")
print("  (CURES study: ~18% pre-diabetes → T2DM in 3 years in urban Chennai)\n")

# ── 1. Load data, take pre-diabetes patients ────────────────────────────────
df = load_diabetes_data(use_cache=True)
feature_cols = [c for c in get_feature_list('diabetes', include_engineered=True) if c in df.columns]

pre_diabetes = df[df['diabetes_status'] == 1].copy()
print(f"Pre-diabetes patients available for simulation: {len(pre_diabetes):,}")

if len(pre_diabetes) < 100:
    print("⚠ Too few pre-diabetes patients for simulation. Check labeling.")
    sys.exit(0)

# ── 2. Generate synthetic outcomes ─────────────────────────────────────────
# Indian conversion rates from CURES longitudinal data:
#   20% progress to T2DM within 1-3 years (conservative estimate)
#   70% remain pre-diabetic
#   10% revert to normal
CONVERSION_RATE = 0.20
PERSIST_RATE    = 0.70
REVERT_RATE     = 0.10

n_synth = len(pre_diabetes)
rand = np.random.random(n_synth)
outcomes = np.where(rand < CONVERSION_RATE, 1, 0)  # 1 = developed T2DM

n_pos = outcomes.sum()
n_neg = n_synth - n_pos
print(f"\nSynthetic outcomes: {n_pos:,} T2DM progressors, {n_neg:,} non-progressors")
print(f"Simulated progression rate: {n_pos/n_synth*100:.1f}% (target: {CONVERSION_RATE*100}%)")

X_synth = pre_diabetes[feature_cols].copy()
y_synth = pd.Series(outcomes, index=pre_diabetes.index, name='outcome')

# ── 3. Phase 1 baseline (no outcome data) ─────────────────────────────────
# Baseline: model that only learned from calculator distillation
# We simulate this as a model trained on all non-outcome features
# For simplicity, use a quick LightGBM/LogReg on Phase 1 labels as baseline
_, df_val, df_test, _ = prepare_for_training(df)

try:
    import lightgbm as lgb
    phase1_baseline = lgb.LGBMClassifier(
        n_estimators=100, num_leaves=31, learning_rate=0.05,
        objective='binary', random_state=42, verbose=-1
    )
    # Train on Phase 1 labels (normal vs not-normal as proxy)
    X_p1 = df[feature_cols].copy()
    y_p1 = (df["diabetes_status"].fillna(-1).astype(int) == 2).astype(int)  # binary: diabetes vs rest
    valid = y_p1.notna() & X_p1.notna().any(axis=1)
    phase1_baseline.fit(X_p1[valid], y_p1[valid])
    baseline_label = 'LightGBM Phase 1'
except ImportError:
    from sklearn.linear_model import LogisticRegression
    phase1_baseline = LogisticRegression(max_iter=500, random_state=42)
    X_p1 = df[feature_cols].fillna(df[feature_cols].median()).copy()
    y_p1 = (df["diabetes_status"].fillna(-1).astype(int) == 2).astype(int)
    valid = y_p1.notna()
    phase1_baseline.fit(X_p1[valid], y_p1[valid])
    baseline_label = 'LogReg Phase 1'

# Evaluate baseline on synthetic outcomes
X_synth_filled = X_synth.fillna(X_synth.median())
try:
    baseline_prob = phase1_baseline.predict_proba(X_synth_filled)[:, 1]
    baseline_auc  = roc_auc_score(y_synth, baseline_prob)
    print(f"\nPhase 1 baseline AUC on synthetic outcomes: {baseline_auc:.4f}")
except Exception as e:
    print(f"Baseline eval failed: {e}")
    baseline_auc = None

# ── 4. Alpha sweep: simulate as N_outcomes grows ───────────────────────────
# For each alpha, blend Phase1 signal with outcome-based signal:
#   alpha=0: use Phase1 calculator pseudo-labels as target
#   alpha=1: use real outcome labels as target
# We approximate by training on a weighted mix.

print("\nRunning alpha sweep...")
alphas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
N_THRESHOLD = 500  # alpha formula: alpha_effective = min(1.0, N_outcomes / N_THRESHOLD)

alpha_results = []

for alpha in alphas:
    # Subsample outcomes to simulate N_outcomes
    n_outcomes = int(alpha * len(pre_diabetes))
    if n_outcomes < 10 and alpha > 0:
        alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan})
        continue

    try:
        if alpha == 0:
            # Pure Phase 1 — use calculator labels
            X_cv = df[feature_cols].fillna(df[feature_cols].median()).copy()
            y_cv = (df["diabetes_status"].fillna(-1).astype(int) == 2).astype(int)
            valid = y_cv.notna()
        else:
            # Sample n_outcomes from synthetic data
            idx = np.random.choice(len(X_synth_filled), size=min(n_outcomes, len(X_synth_filled)),
                                   replace=False)
            X_cv = X_synth_filled.iloc[idx]
            y_cv = y_synth.iloc[idx]

        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=100, num_leaves=31, learning_rate=0.05,
                objective='binary', random_state=42, verbose=-1
            )
        except ImportError:
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(max_iter=500, random_state=42)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if y_cv.nunique() < 2 or len(y_cv) < 20:
            alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan})
            continue

        scores = cross_val_score(model, X_cv, y_cv, cv=cv, scoring='roc_auc')
        auc = scores.mean()
        alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': round(auc, 4)})
        print(f"  alpha={alpha:.1f}  N_outcomes={n_outcomes:,}  CV AUC={auc:.4f} ± {scores.std():.4f}")

    except Exception as e:
        print(f"  alpha={alpha:.1f} failed: {e}")
        alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan})

alpha_df = pd.DataFrame(alpha_results)

# ── 5. Plot: alpha vs AUC ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: alpha vs AUC
ax = axes[0]
valid_rows = alpha_df.dropna(subset=['auc'])
ax.plot(valid_rows['alpha'], valid_rows['auc'], 'o-', color='steelblue',
        linewidth=2, markersize=8, label='Phase 2 model')
if baseline_auc:
    ax.axhline(baseline_auc, color='green', linestyle='--', linewidth=1.5,
               label=f'{baseline_label} ({baseline_auc:.3f})')
ax.set_xlabel('Alpha (weight of real outcome data)')
ax.set_ylabel('CV AUC-ROC (binary: progressed to T2DM?)')
ax.set_title('Alpha Sweep: Phase 2 Simulation\n(Synthetic outcomes — CURES conversion rates)')
ax.legend()
ax.grid(alpha=0.3)
ax.set_xlim(-0.05, 1.05)

# Right: N_outcomes vs AUC
ax = axes[1]
N_vals = np.arange(0, len(pre_diabetes), max(1, len(pre_diabetes) // 20))
alpha_eff = np.minimum(1.0, N_vals / N_THRESHOLD)
ax.plot(N_vals, alpha_eff, color='coral', linewidth=2)
ax.axvline(N_THRESHOLD, color='red', linestyle='--', linewidth=1.2,
           label=f'N_threshold={N_THRESHOLD}')
ax.set_xlabel('N real outcomes collected')
ax.set_ylabel('Effective alpha (weight on outcomes)')
ax.set_title(f'Alpha = min(1.0, N / {N_THRESHOLD})\n(Self-calibration loop schedule)')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'phase2_simulation.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: results/phase2_simulation.png")

# ── 6. Save results ────────────────────────────────────────────────────────
alpha_df.to_csv(RESULTS_DIR / 'phase2_alpha_sweep.csv', index=False)
print("Saved: results/phase2_alpha_sweep.csv")

results_summary = {
    'simulation_type': 'synthetic_phase2',
    'n_pre_diabetes_patients': len(pre_diabetes),
    'simulated_conversion_rate': CONVERSION_RATE,
    'source': 'Anjana RM et al., Diabetologia 2015 (CURES study)',
    'n_threshold': N_THRESHOLD,
    'alpha_formula': 'alpha = min(1.0, N_outcomes / 500)',
    'baseline_auc_phase1': baseline_auc,
    'alpha_sweep_results': alpha_df.to_dict('records'),
}
with open(RESULTS_DIR / 'phase2_simulation_results.json', 'w') as f:
    json.dump(results_summary, f, indent=2)
print("Saved: results/phase2_simulation_results.json")

# ── 7. Summary ─────────────────────────────────────────────────────────────
print("\n=== Summary ===")
print(f"Phase 1 baseline AUC (calculator distillation): {baseline_auc}")
best_alpha_row = alpha_df.dropna(subset=['auc']).sort_values('auc', ascending=False).iloc[0]
print(f"Best simulated Phase 2 AUC: {best_alpha_row['auc']} at alpha={best_alpha_row['alpha']}")
print(f"\nWhat we need for real Phase 2:")
print(f"  - {N_THRESHOLD}+ labeled (pre-diabetes → T2DM) transitions")
print(f"  - Source: ICMR-INDIAB longitudinal or MDRF-CURES MoU")
print(f"  - Current status: PENDING")
