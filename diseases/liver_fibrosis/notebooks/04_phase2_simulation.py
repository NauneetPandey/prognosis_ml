"""
Notebook 04 — Liver Fibrosis: Phase 2 Simulation
Option A: Synthetic transitions from indeterminate FIB-4 patients
Option B: ILPD dataset (real Indian liver disease labels)
Run: python diseases/liver_fibrosis/notebooks/04_phase2_simulation.py
"""
import sys, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold

from diseases.liver_fibrosis.data_prep import load_liver_data, load_ilpd, prepare_for_training, get_X_y
from shared.feature_engineer import get_feature_list

RESULTS_DIR = PROJECT_ROOT / 'diseases' / 'liver_fibrosis' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(42)

print("=== Liver Fibrosis: Phase 2 Simulation ===\n")
print("Option A: Synthetic indeterminate→high-risk transitions (simulation)")
print("Option B: ILPD real Indian liver disease labels (n=583)")

df = load_liver_data(use_cache=True)
feature_cols = [c for c in get_feature_list('liver_fibrosis', include_engineered=True) if c in df.columns]

# ── Option B: ILPD (real data, small n) ───────────────────────────────────
ilpd_df = load_ilpd()
if ilpd_df is not None:
    ilpd_feats = [c for c in feature_cols if c in ilpd_df.columns]
    print(f"\n[Option B] ILPD available: {len(ilpd_df)} patients, {len(ilpd_feats)} overlapping features")
    if len(ilpd_feats) >= 4:
        X_ilpd = ilpd_df[ilpd_feats].fillna(ilpd_df[ilpd_feats].median())
        y_ilpd = ilpd_df['liver_disease'].astype(int)
        print(f"  Liver disease positive: {y_ilpd.sum()} ({y_ilpd.mean()*100:.1f}%)")

        try:
            import lightgbm as lgb
            mdl = lgb.LGBMClassifier(n_estimators=100, objective='binary', random_state=42, verbose=-1)
        except ImportError:
            from sklearn.linear_model import LogisticRegression
            mdl = LogisticRegression(max_iter=500, random_state=42)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(mdl, X_ilpd, y_ilpd, cv=cv, scoring='roc_auc')
        print(f"  ILPD 5-fold CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")
        print("  (Note: broad 'liver disease' label — Phase 2 real target = biopsy/Fibroscan)")
    else:
        print(f"  Only {len(ilpd_feats)} overlapping features — insufficient for ILPD training")
else:
    print("\n[Option B] ILPD not found. Download with:")
    print('  wget "https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20%28ILPD%29.csv" -O data/external/ilpd.csv')

# ── Option A: Synthetic Phase 2 ───────────────────────────────────────────
print("\n[Option A] Synthetic phase 2 using indeterminate FIB-4 patients...")

indeterminate = df[df['fib4_class'] == 1].copy()
print(f"Indeterminate FIB-4 patients: {len(indeterminate):,}")

if len(indeterminate) < 50:
    print("⚠ Too few indeterminate patients. Check FIB-4 labeling.")
else:
    # Indian NAFLD progression estimates:
    # ~20-30% of NAFLD patients progress to fibrosis over 3-5 years
    # Source: Singh S et al., Clin Gastroenterol Hepatol 2015
    PROGRESSION_RATE = 0.25
    n = len(indeterminate)
    outcomes = (np.random.random(n) < PROGRESSION_RATE).astype(int)
    print(f"Simulated progressors: {outcomes.sum()} ({outcomes.mean()*100:.1f}%)")
    print("Source: Singh S et al., Clin Gastroenterol Hepatol 2015")

    X_synth = indeterminate[feature_cols].fillna(indeterminate[feature_cols].median())
    y_synth = pd.Series(outcomes, index=indeterminate.index)

    # Alpha sweep
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    N_THRESHOLD = 300
    alpha_results = []

    # Phase 1 baseline
    df_train, df_val, df_test, _ = prepare_for_training(df)
    X_all = df[feature_cols].fillna(df[feature_cols].median())
    y_p1 = (df["fib4_class"].fillna(-1).astype(int) == 2).astype(int)
    valid = y_p1.notna()
    try:
        import lightgbm as lgb
        baseline_mdl = lgb.LGBMClassifier(n_estimators=100, objective='binary', random_state=42, verbose=-1)
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        baseline_mdl = LogisticRegression(max_iter=500, random_state=42)
    baseline_mdl.fit(X_all[valid], y_p1[valid])
    try:
        baseline_auc = roc_auc_score(y_synth, baseline_mdl.predict_proba(X_synth)[:,1])
        print(f"\nPhase 1 baseline AUC on synthetic outcomes: {baseline_auc:.4f}")
    except: baseline_auc = None

    for alpha in alphas:
        n_outcomes = int(alpha * len(indeterminate))
        if n_outcomes < 10 and alpha > 0:
            alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan}); continue
        try:
            if alpha == 0:
                X_cv = X_all[valid]; y_cv = y_p1[valid]
            else:
                idx = np.random.choice(len(X_synth), size=min(n_outcomes,len(X_synth)), replace=False)
                X_cv = X_synth.iloc[idx]; y_cv = y_synth.iloc[idx]
            if y_cv.nunique() < 2 or len(y_cv) < 20:
                alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan}); continue
            try:
                import lightgbm as lgb
                m = lgb.LGBMClassifier(n_estimators=100, objective='binary', random_state=42, verbose=-1)
            except: from sklearn.linear_model import LogisticRegression; m = LogisticRegression(max_iter=300)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(m, X_cv, y_cv, cv=cv, scoring='roc_auc')
            auc = scores.mean()
            alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': round(auc,4)})
            print(f"  alpha={alpha:.1f}  N={n_outcomes:,}  CV AUC={auc:.4f}")
        except Exception as e:
            alpha_results.append({'alpha': alpha, 'n_outcomes': n_outcomes, 'auc': np.nan})

    alpha_df = pd.DataFrame(alpha_results)
    alpha_df.to_csv(RESULTS_DIR / 'phase2_alpha_sweep.csv', index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    valid_rows = alpha_df.dropna(subset=['auc'])
    ax.plot(valid_rows['alpha'], valid_rows['auc'], 'o-', color='coral', linewidth=2, markersize=8, label='Phase 2 model')
    if baseline_auc:
        ax.axhline(baseline_auc, color='steelblue', linestyle='--', linewidth=1.5, label=f'Phase 1 baseline ({baseline_auc:.3f})')
    ax.axvline(min(1.0, len(indeterminate)/N_THRESHOLD), color='gray', linestyle=':', label=f'alpha_eff at N={len(indeterminate)}')
    ax.set_xlabel('Alpha (weight of real outcome data)'); ax.set_ylabel('CV AUC-ROC')
    ax.set_title('Liver Fibrosis Phase 2 Simulation\n(Synthetic outcomes — indeterminate FIB-4 patients)')
    ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'phase2_simulation.png', dpi=150, bbox_inches='tight')
    print("\nSaved: phase2_simulation.png")

    summary = {
        'n_indeterminate_patients': len(indeterminate),
        'simulated_progression_rate': PROGRESSION_RATE,
        'source': 'Singh S et al., Clin Gastroenterol Hepatol 2015',
        'n_threshold': N_THRESHOLD,
        'alpha_formula': 'alpha = min(1.0, N_outcomes / 300)',
        'baseline_auc_phase1': baseline_auc,
        'alpha_sweep': alpha_df.to_dict('records'),
    }
    with open(RESULTS_DIR / 'phase2_simulation_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("Saved: phase2_simulation_results.json")

print("\n=== Phase 2 Simulation Complete ===")
print("Real Phase 2 requires:")
print("  - ILBS Delhi cohort (biopsy-confirmed F3-F4) — contact ilbs.in")
print("  - Minimum 300 labeled cases")
