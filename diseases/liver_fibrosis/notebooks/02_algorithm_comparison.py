"""
Notebook 02 — Liver Fibrosis: Algorithm Comparison
Run: python diseases/liver_fibrosis/notebooks/02_algorithm_comparison.py
"""
import sys, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from diseases.liver_fibrosis.data_prep import load_liver_data, prepare_for_training
from diseases.liver_fibrosis.train import run_algorithm_comparison, ALGORITHM_MAP
from shared.evaluator import make_comparison_table

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
RESULTS_DIR = PROJECT_ROOT / 'diseases' / 'liver_fibrosis' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=== Liver Fibrosis: Algorithm Comparison ===\n")

df = load_liver_data(use_cache=True)
df_train, df_val, df_test, feature_cols = prepare_for_training(df)
print(f"Train={len(df_train):,}  Val={len(df_val):,}  Test={len(df_test):,}")

all_results = run_algorithm_comparison(
    df_train, df_val, feature_cols,
    algorithms=list(ALGORITHM_MAP.keys()),
    n_classes=3, target_col='fib4_class',
)
print(f"\nCompleted {len(all_results)} runs.")

comparison_df = make_comparison_table(all_results)
comparison_df.to_csv(RESULTS_DIR / 'algorithm_comparison.csv', index=False)
print("\n=== Algorithm Comparison — Validation Set ===")
print(comparison_df[['Algorithm','AUC-ROC','AUC-PR','Brier Score','F1 (macro)']].to_string(index=False))

# Bar chart
best_per_alg = (
    pd.DataFrame(all_results).groupby('algorithm')['auc_roc']
    .max().reset_index().sort_values('auc_roc', ascending=False)
)
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(best_per_alg['algorithm'], best_per_alg['auc_roc'],
              color=sns.color_palette('Set2', len(best_per_alg)), edgecolor='none')
ax.axhline(0.85, color='red', linestyle='--', label='Target AUC=0.85')
ax.axhline(0.75, color='orange', linestyle=':', label='Min AUC=0.75')
for bar, val in zip(bars, best_per_alg['auc_roc']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f'{val:.4f}', ha='center', fontsize=10)
ax.set_ylim(0.5, 1.0); ax.set_ylabel('Validation AUC-ROC')
ax.set_title('Best AUC-ROC per Algorithm — Liver Fibrosis (FIB-4 target)')
ax.legend(); plt.tight_layout()
plt.savefig(RESULTS_DIR / 'algo_comparison_auc_bar.png', dpi=150, bbox_inches='tight')
print("\nSaved: algo_comparison_auc_bar.png")

# Compare with diabetes result if available
diabetes_comp_path = PROJECT_ROOT / 'diseases' / 'diabetes' / 'results' / 'algorithm_comparison.csv'
if diabetes_comp_path.exists():
    diab_df = pd.read_csv(diabetes_comp_path)
    liver_best = best_per_alg.iloc[0]
    diab_best  = diab_df.iloc[0]
    print(f"\n=== Cross-Disease: Winner Comparison ===")
    print(f"Diabetes best  : {diab_best['Algorithm']} (AUC={diab_best['AUC-ROC']:.4f})")
    print(f"Liver best     : {liver_best['algorithm']} (AUC={liver_best['auc_roc']:.4f})")
    same = diab_best['Algorithm'] == liver_best['algorithm']
    print(f"Same algorithm?: {'YES' if same else 'NO — per-disease independence confirmed'}")

best = all_results[0]
best_config = {'algorithm': best.get('algorithm'), 'algorithm_key': best.get('algorithm_key'),
               'hyperparameters': best.get('hyperparameters'), 'val_auc_roc': best.get('auc_roc')}
with open(RESULTS_DIR / 'best_algorithm_config.json', 'w') as f:
    json.dump(best_config, f, indent=2)
print(f"\nBest: {best['algorithm']} AUC={best['auc_roc']:.4f}")
print("=== Algorithm Comparison Complete ===")
