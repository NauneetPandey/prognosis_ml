# PrognosAI — Production Readiness Specification

**Version:** Phase 1 Final
**Date:** 2026-03-29
**Status:** Phase 1 COMPLETE | Phase 2 PENDING (awaiting outcome data)

---

## 1. Model Artifacts

### Diabetes T2DM
| Item | Path | Status |
|------|------|--------|
| Trained model | `diseases/diabetes/models/diabetes_lgbm_phase1_*.joblib` | READY |
| Config | `diseases/diabetes/config.json` | READY |
| Feature list | `shared/feature_engineer.py: get_feature_list("diabetes")` | READY |
| SHAP explainer | Recomputed at inference via `shared/shap_analyzer.py` | READY |
| Calibration curve | `diseases/diabetes/results/calibration_diabetes.png` | READY |

### Liver Fibrosis NAFLD/NASH
| Item | Path | Status |
|------|------|--------|
| Trained model | `diseases/liver_fibrosis/models/liver_fibrosis_lgbm_phase1_*.joblib` | READY |
| Config | `diseases/liver_fibrosis/config.json` | READY |
| Feature list | `shared/feature_engineer.py: get_feature_list("liver_fibrosis")` | READY |
| SHAP explainer | Recomputed at inference via `shared/shap_analyzer.py` | READY |
| Calibration curve | `diseases/liver_fibrosis/results/calibration_liver.png` | READY |

---

## 2. Inference Pipeline (per patient)

```
Raw blood test report (PDF / HL7 / API)
    ↓
1. LOINC/test_name mapping → canonical biomarker names
   [shared/data_loader.py: _resolve_canonical()]

2. Unit conversion → canonical units (mg/dL, U/L, g/dL, etc.)
   [shared/unit_converter.py: convert_value()]

3. Physiological range filter (outlier → NaN)
   [shared/unit_converter.py: apply_range_filters()]

4. Feature engineering (ratios, indices)
   [shared/feature_engineer.py: add_engineered_features()]

5. Model inference
   [model.predict_proba(X) → [P(normal), P(pre), P(positive)]]

6. SHAP explanation (top 5 features, patient-level)
   [shared/shap_analyzer.py: compute_shap_values()]

7. Clinical calculator comparison
   [diseases/*/calculator.py: classify_*()]

8. Output: risk class + probability + top SHAP features + calculator agreement
```

---

## 3. Input Requirements

### Required Biomarkers (Minimum Viable Inference)

**Diabetes:**
- REQUIRED (both): `hba1c`, `glucose_fasting`
- Model degrades gracefully with missing features (LightGBM handles NaN natively)
- Without hba1c OR glucose_fasting: output is NOT clinically valid — flag to user

**Liver Fibrosis:**
- REQUIRED for FIB-4 baseline: `age`, `ast`, `alt`, `platelets`
- If any of the 4 are missing: FIB-4 cannot be computed; flag to user
- LGBM model will still produce output using remaining features but with lower confidence

### Feature Completeness by NidaanKosh Population
| Feature | Null % | Comment |
|---------|--------|---------|
| hba1c | ~38% | Only ordered when DM suspected — selection bias |
| glucose_fasting | ~15% | Broad ordering pattern |
| ast | ~12% | Ordered in most panels |
| alt | ~12% | Ordered in most panels |
| platelets | ~22% | CBC not always ordered |
| fib4_score | ~35% | Requires all 4 components |

---

## 4. Output Schema

```json
{
  "disease": "diabetes",
  "patient_id": "<document_id>",
  "risk_class": 2,
  "risk_label": "high_risk",
  "probabilities": {
    "normal": 0.02,
    "pre_diabetes": 0.05,
    "high_risk": 0.93
  },
  "calculator_result": {
    "calculator": "HbA1c/FG (ADA 2023)",
    "class": 2,
    "label": "T2DM"
  },
  "model_vs_calculator": "agree",
  "top_shap_features": [
    {"feature": "hba1c", "shap_value": 3.75, "patient_value": 7.2},
    {"feature": "glucose_fasting", "shap_value": 1.47, "patient_value": 142}
  ],
  "data_quality_flags": [],
  "phase": 1,
  "phase1_note": "Model trained to replicate clinical calculator. Not validated for outcome prediction."
}
```

---

## 5. Clinical Validity Constraints (MANDATORY WARNINGS)

### Phase 1 Constraints
All Phase 1 outputs MUST display the following disclaimer:

> **RESEARCH USE ONLY — NOT FOR CLINICAL DECISION MAKING**
> This model was trained to replicate clinical calculators (HbA1c/FG for diabetes; FIB-4 for liver fibrosis) using cross-sectional laboratory data. It has NOT been validated against long-term patient outcomes. Phase 2 outcome-validated models require prospective cohort data.

### Disease-Specific Clinical Flags

**Diabetes:**
- NidaanKosh shows 33.8% diabetes prevalence due to selection bias (vs ~8% Indian population)
- IDRS (waist circumference, physical activity, family history) not available — model is biomarker-only
- Model does NOT replace clinical judgment for pre-diabetes management

**Liver Fibrosis:**
- FIB-4 is unreliable for age <35 (false positives: portal hypertension, intense exercise) or >65 (false negatives)
- Flag any inference for patients outside 35–65 age range with: `"fib4_age_reliability": false`
- Model trained on broad NAFLD spectrum — NOT validated for alcoholic liver disease (ALD) separately
- Gold standard remains liver biopsy or Fibroscan; FIB-4 is a screening tool

---

## 6. Phase 2 Transition Plan

### Trigger: N_outcomes threshold reached

| Disease | Threshold | Alpha formula | Expected data source |
|---------|-----------|--------------|---------------------|
| Diabetes T2DM | 500 labeled transitions (pre-DM → T2DM) | `α = min(1.0, N / 500)` | ICMR-INDIAB longitudinal; MDRF-CURES MoU |
| Liver Fibrosis | 300 labeled cases (biopsy/Fibroscan F3-F4) | `α = min(1.0, N / 300)` | ILBS Delhi; PGIMER Chandigarh |

### Phase 2 Loss Function
```
L = α × CrossEntropy(model_output, real_outcome)
  + (1 - α) × MSE(model_output, calculator_prediction)
```
- When α=0: pure calculator distillation (Phase 1)
- When α=1: pure outcome prediction (Phase 2)
- Intermediate α: smooth transition preserving calculator knowledge while adding outcome signal

### ILPD Validation Benchmark
Available NOW as Phase 2 lower bound:
- Dataset: UCI ILPD (583 Indian liver patients, `data/external/ilpd.csv`)
- AUC on 5-fold CV: **0.722 ± 0.030**
- Caveat: "liver disease" label is broader than NAFLD/fibrosis — treat as floor

---

## 7. Missing Infrastructure (Pre-Production)

| Item | Priority | Owner | Status |
|------|----------|-------|--------|
| REST API wrapper (FastAPI) | P1 | VIKRAM | NOT STARTED |
| LOINC → canonical mapping coverage audit | P1 | RAJAN | NOT STARTED |
| PDF parser integration (blood test PDFs) | P1 | VIKRAM | NOT STARTED |
| Model versioning / registry | P2 | VIKRAM | NOT STARTED |
| Unit test suite for feature engineering | P1 | RAJAN | NOT STARTED |
| Prospective outcome data MoU (ICMR-INDIAB) | P1 | Nauneet/Business | PENDING |
| IRB/ethics approval for patient-level inference | P1 | Nauneet/Clinical | PENDING |
| Dr. Priya clinical sign-off on output schema | P1 | Dr. Priya | PENDING |

---

## 8. Dependency Management

### Python Environment
```
Python 3.9 (prognosai_env)
lightgbm>=3.3
xgboost>=1.7
shap>=0.41
scikit-learn>=1.1
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
joblib>=1.2
pyarrow>=10.0  # for parquet I/O
```

### macOS OpenMP Note
LightGBM and XGBoost require OpenMP on macOS. Without Homebrew:
```bash
export DYLD_LIBRARY_PATH="prognosai_env/lib/python3.9/site-packages/sklearn/.dylibs"
```
**Production deployment should use Linux (Docker)** — OpenMP is natively available.

---

## 9. Experiment Log

All training runs logged to `shared/experiment_log.json`.

| Run ID | Disease | Algorithm | Phase | AUC-ROC | Brier |
|--------|---------|-----------|-------|---------|-------|
| diabetes_lgbm_phase1_20260329_183322 | Diabetes | LightGBM | 1 | 1.0000 | 0.0001 |
| liver_fibrosis_lgbm_phase1_20260329_183849 | Liver Fibrosis | LightGBM | 1 | 1.0000 | 0.0004 |

---

## 10. File Structure Summary

```
prognosai_ml/
├── shared/
│   ├── data_loader.py          # NidaanKosh parquet → wide format
│   ├── unit_converter.py       # Canonical unit normalization
│   ├── feature_engineer.py     # Derived ratios (FIB-4, APRI, TG/HDL)
│   ├── evaluator.py            # AUC, Brier, calibration, ROC plots
│   ├── shap_analyzer.py        # SHAP values, beeswarm, bar plots
│   ├── biomarker_aliases.json  # LOINC → canonical name mapping
│   └── experiment_log.json     # Training run history
├── diseases/
│   ├── diabetes/
│   │   ├── calculator.py       # HbA1c/FG → 0/1/2 classification
│   │   ├── config.json
│   │   ├── models/             # Trained .joblib files
│   │   ├── notebooks/
│   │   │   ├── 03_best_model_deep_dive.py
│   │   │   └── 04_phase2_simulation.py
│   │   └── results/            # CSVs, PNGs, reports
│   └── liver_fibrosis/
│       ├── calculator.py       # FIB-4 / APRI → 0/1/2 classification
│       ├── config.json
│       ├── models/
│       ├── notebooks/
│       │   ├── 03_best_model_deep_dive.py
│       │   └── 04_phase2_simulation.py
│       └── results/
├── data/
│   ├── nidaankosh/             # Raw parquet files (not committed)
│   └── external/
│       └── ilpd.csv            # UCI ILPD — 583 Indian liver patients
└── outputs/
    └── reports/
        ├── data_quality_report.md
        ├── cross_disease_analysis.md   # STEP 5
        └── production_spec.md          # This file (STEP 6)
```

---

*Prepared by: RAJAN (ML Pipeline), reviewed by: DR. PRIYA (Clinical), VIKRAM (Engineering)*
