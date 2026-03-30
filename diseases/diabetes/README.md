# Diabetes (T2DM) Model

**ICD-10:** E11 | **Status:** Phase 1 in development

## Clinical Calculator: HbA1c / Fasting Glucose Classification

Primary pseudo-label source for Phase 1 distillation.


| Category     | HbA1c (NGSP %) | Fasting Glucose (mg/dL) |
| ------------ | -------------- | ----------------------- |
| Normal       | < 5.7          | < 100                   |
| Pre-diabetes | 5.7 – 6.4      | 100 – 125               |
| Diabetes     | ≥ 6.5          | ≥ 126                   |


*Sources: ADA Standards of Medical Care 2024; ICMR Clinical Practice Guidelines 2018.*

## Secondary Calculator: IDRS

**Cannot be computed from NidaanKosh alone** (requires waist circumference, physical activity, family history).
IDRS is available for validation when questionnaire data is collected.

*Source: Mohan V et al., JAPI 2005. PMID: 16334673.*

## Features


| Tier       | Features                                            |
| ---------- | --------------------------------------------------- |
| Primary    | glucose_fasting, hba1c                              |
| Secondary  | triglycerides, hdl, total_cholesterol, ldl, non_hdl |
| Tertiary   | uric_acid, alt, ast, ggt, creatinine, haemoglobin   |
| Engineered | tg_hdl_ratio, ast_alt_ratio, non_hdl_calc           |


## Phase 1 Dataset

**NidaanKosh** — 100K Indian patients, cross-sectional.

- ~72,886 patients with HbA1c
- ~66,281 patients with fasting glucose
- ~45,000+ patients with both (for best-quality labels)

**Note: NidaanKosh shows high apparent diabetes prevalence (~35-40%). This is selection bias — people who get blood tests are more likely to be unwell. Do NOT interpret as population prevalence.**

## Phase 2 Requirements

- **Dataset needed:** Longitudinal cohort with confirmed T2DM outcomes at 1-3 year follow-up
- **Sources being pursued:** ICMR-INDIAB longitudinal waves, MDRF-CURES/CUPS
- **Minimum:** 500 labeled transitions (normal/prediabetes → T2DM)
- **Status:** PENDING — MoU with ICMR not yet signed

## Files


| File                                      | Purpose                                                  |
| ----------------------------------------- | -------------------------------------------------------- |
| `calculator.py`                           | HbA1c/FG classification + IDRS implementation            |
| `config.json`                             | Feature list, thresholds, training config                |
| `data_prep.py`                            | Load NidaanKosh, select features, generate labels, split |
| `train.py`                                | Algorithm comparison loop + final model training         |
| `evaluate.py`                             | SHAP analysis, calibration, calculator agreement, report |
| `notebooks/01_eda.ipynb`                  | Exploratory data analysis                                |
| `notebooks/02_algorithm_comparison.ipynb` | Compare 5 algorithms empirically                         |
| `notebooks/03_best_model_deep_dive.ipynb` | SHAP, calibration, feature discovery                     |
| `notebooks/04_phase2_simulation.ipynb`    | Simulate outcome-based retraining                        |


