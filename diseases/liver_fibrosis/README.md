# Liver Fibrosis (NAFLD/NASH) Model

**ICD-10:** K76.0 | **Status:** Phase 1 in development

## Clinical Calculators

### FIB-4 Index (Primary)
FIB-4 = (age × AST) / (platelets × √ALT)

| Risk Category | FIB-4 Score | Notes |
|---|---|---|
| Low risk | < 1.30 | NPV ~90% for advanced fibrosis |
| Indeterminate | 1.30 – 2.67 | Needs additional workup |
| High risk | > 2.67 | PPV ~80% for advanced fibrosis |

**Limitations:** Unreliable for age < 35 (false positives) or > 65 (false negatives).

*Source: Sterling RK et al., Hepatology 2006. DOI: 10.1002/hep.21178*

### APRI (Secondary)
APRI = (AST / 40 × 100) / platelets

| Risk | APRI |
|---|---|
| Low fibrosis | < 0.5 |
| Indeterminate | 0.5 – 1.5 |
| Significant fibrosis | ≥ 1.5 |

*Source: Wai CT et al., Hepatology 2003. DOI: 10.1053/jhep.2003.50178*

### De Ritis Ratio (Supplementary)
AST/ALT ratio — context signal, not a standalone risk calculator.
- < 0.8: NAFLD pattern (ALT dominates)
- > 2.0: Alcoholic liver disease pattern

## Features

| Tier | Features |
|---|---|
| Primary | ast, alt, platelets |
| Secondary | ggt, alp, albumin, bilirubin_total, bilirubin_direct, protein_total, globulin, ag_ratio |
| Tertiary | glucose_fasting, hba1c, triglycerides, hdl, uric_acid, creatinine |
| Engineered | ast_alt_ratio, fib4_score, apri_score, tg_hdl_ratio |

## Datasets

### Phase 1: NidaanKosh
- ~86K patients with AST, ~89K with ALT, ~97K with platelets
- ~82K patients with all 3 FIB-4 components + age → FIB-4 computable
- Cross-sectional — labels are FIB-4/APRI scores, not biopsies

### Phase 2 (pending)
- **ILBS Delhi liver cohort** — biopsy-confirmed fibrosis staging
- **ILPD dataset** (available now) — 583 Indian patients, broad liver disease label

## ILPD Dataset (Available)
- 583 records from Andhra Pradesh, India
- Features: age, gender, bilirubin_total, bilirubin_direct, ALP, ALT, AST, total_protein, albumin, A/G ratio
- Label: 1=liver disease, 0=no (broad label, not fibrosis-specific)
- Use: Phase 2 pipeline validation + directional external validation

Download: `wget "https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20%28ILPD%29.csv" -O data/external/ilpd.csv`

## Files

| File | Purpose |
|---|---|
| `calculator.py` | FIB-4, APRI, De Ritis implementations |
| `config.json` | Feature list, thresholds, training config |
| `data_prep.py` | Load NidaanKosh + ILPD, generate labels, split |
| `train.py` | Algorithm comparison loop + final model training |
| `evaluate.py` | SHAP, calibration, calculator agreement, ILPD validation |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |
| `notebooks/02_algorithm_comparison.ipynb` | Compare 5 algorithms |
| `notebooks/03_best_model_deep_dive.ipynb` | SHAP, calibration, feature discovery |
| `notebooks/04_phase2_simulation.ipynb` | Simulate outcome retraining with ILPD |
