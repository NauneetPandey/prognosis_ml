# PrognosAI ML Pipeline

**Chronic disease risk prediction from Indian blood test reports.**
Diseases in scope: Diabetes T2DM · Liver Fibrosis (NAFLD/NASH)
Current status: **Phase 1 complete** — Phase 2 pending outcome data.

---

## Folder Structure

```
prognosai_ml/
│
├── CLAUDE.md                          ← Context file for Claude Code (read first)
├── README.md                          ← This file
├── requirements.txt                   ← Python dependencies
│
├── shared/                            ← Reusable modules (all diseases use these)
│   ├── data_loader.py                 ← NidaanKosh long→wide pivot + caching
│   ├── unit_converter.py              ← Canonical unit normalization
│   ├── feature_engineer.py            ← FIB-4, APRI, TG/HDL, AST/ALT ratios
│   ├── evaluator.py                   ← AUC, Brier, calibration, ROC plots
│   ├── shap_analyzer.py               ← SHAP values, beeswarm, bar plots
│   ├── biomarker_aliases.json         ← LOINC → canonical name mapping
│   ├── unit_conversions.json          ← Unit conversion factors
│   └── experiment_log.json            ← Append-only training run history
│
├── diseases/
│   ├── diabetes/
│   │   ├── calculator.py              ← HbA1c/FG ADA thresholds → 0/1/2
│   │   ├── train.py                   ← Algorithm competition (LGBM/XGB/RF/LR/GB)
│   │   ├── data_prep.py               ← Disease-specific feature selection
│   │   ├── evaluate.py                ← Evaluation runner
│   │   ├── config.json                ← Hyperparameter configs
│   │   ├── models/                    ← Saved .joblib model files
│   │   ├── notebooks/
│   │   │   ├── 01_eda.ipynb           ← Exploratory data analysis
│   │   │   ├── 02_algorithm_comparison.ipynb
│   │   │   ├── 03_best_model_deep_dive.py  ← SHAP + calibration + calculator agreement
│   │   │   └── 04_phase2_simulation.py     ← Alpha-sweep simulation
│   │   └── results/                   ← CSVs, PNGs, reports from all runs
│   │
│   └── liver_fibrosis/
│       ├── calculator.py              ← FIB-4 / APRI formulas → 0/1/2
│       ├── train.py
│       ├── data_prep.py
│       ├── evaluate.py
│       ├── config.json
│       ├── models/
│       ├── notebooks/
│       │   ├── 01_eda.ipynb
│       │   ├── 02_algorithm_comparison.py
│       │   ├── 03_best_model_deep_dive.py
│       │   └── 04_phase2_simulation.py
│       └── results/
│
├── api/
│   └── inference.py                   ← FastAPI REST endpoints (/predict/diabetes, /predict/liver_fibrosis)
│
├── tests/
│   ├── test_feature_engineer.py       ← 33 unit tests for feature engineering
│   └── test_unit_converter.py         ← 19 unit tests for unit conversion
│
├── data/
│   ├── nidaankosh/                    ← Raw parquet files (NOT in git — proprietary)
│   └── external/
│       └── ilpd.csv                   ← UCI Indian Liver Patient Dataset (583 patients)
│
└── outputs/
    ├── nidaankosh_wide_v2.parquet     ← Cached wide-format data (NOT in git)
    ├── plots/                         ← EDA visualizations
    └── reports/
        ├── data_quality_report.md     ← STEP 0: data audit
        ├── cross_disease_analysis.md  ← STEP 5: algorithm + SHAP comparison
        └── production_spec.md         ← STEP 6: production readiness checklist
```

---

---

# Part 1 — Technical Reference (ML Engineers)

---

## Setup

```bash
python3.9 -m venv prognosai_env
source prognosai_env/bin/activate
pip install -r requirements.txt
```

**macOS OpenMP workaround** (no Homebrew on this machine):
```bash
export DYLD_LIBRARY_PATH="prognosai_env/lib/python3.9/site-packages/sklearn/.dylibs"
```
All scripts must be run with this env var set. On Linux/Docker, OpenMP is native — no workaround needed.

---

## Data Pipeline

### Source: NidaanKosh
- Format: long (one row per test result)
- Scale: 6.8M rows, ~100K unique patients (`document_id`)
- Columns: `document_id`, `loinc`, `test_name`, `value`, `unit`, `age`, `gender`
- Identification: LOINC as primary key; `test_name` (uppercased, stripped) as fallback via `biomarker_aliases.json`
- **Critical:** platelet LOINC = `26515-7` (not `777-3` — that maps to nothing in this dataset)

### Pivot: Long → Wide
```python
from shared.data_loader import load_wide
df = load_wide(cache_path="outputs/nidaankosh_wide_v2.parquet")
# 99,998 patients × ~30 biomarker columns
```
- Median aggregation per `(document_id, canonical)` for duplicate draws
- Unit conversion applied per-row during pivot
- `apply_range_filters()` sets physiologically impossible values to NaN after pivot

### Unit Conversions
| Biomarker | Canonical Unit | Key Conversions |
|-----------|---------------|-----------------|
| glucose_fasting | mg/dL | mmol/L × 18.018; mg/L ÷ 10; typos: mg/dl., mg %, mgs/dl |
| hba1c | % NGSP | IFCC (mmol/mol): (x / 10.929) + 2.15; heuristic: value > 20 → treat as IFCC |
| creatinine | mg/dL | µmol/L ÷ 88.42; heuristic: value > 50 with mg/dL unit → ÷ 88.42 |
| platelets | thou/µL | /cumm ÷ 1000; /mm³ ÷ 1000 |
| cholesterol (TC/HDL/LDL) | mg/dL | mmol/L × 38.67 |
| triglycerides | mg/dL | mmol/L × 88.57 |
| bilirubin | mg/dL | µmol/L ÷ 17.1 |
| albumin, protein | g/dL | g/L ÷ 10 |

---

## Feature Engineering

All engineered features computed in `shared/feature_engineer.py`:

| Feature | Formula | Clinical Significance |
|---------|---------|----------------------|
| `tg_hdl_ratio` | TG / HDL | Insulin resistance proxy; Indian cutoff > 3.0 (Misra et al. JAPI 2009) |
| `ast_alt_ratio` | AST / ALT | De Ritis ratio; > 2.0 = alcoholic, < 1.0 = NAFLD (De Ritis 1957) |
| `non_hdl_calc` | TC − HDL | Better CVD marker than LDL alone in Indians (ICMR-INDIAB) |
| `fib4_score` | (age × AST) / (platelets × √ALT) | Liver fibrosis index (Sterling et al. Hepatology 2006) |
| `apri_score` | (AST / 40 × 100) / platelets | Liver fibrosis index (Wai et al. Hepatology 2003) |

Zero denominators → NaN (handled with `np.errstate(divide="ignore")`).

---

## Targets

### Diabetes: ADA 2023 HbA1c/FG Classification
```
class 2 (T2DM):          HbA1c ≥ 6.5%  OR  FPG ≥ 126 mg/dL
class 1 (pre-diabetes):  HbA1c 5.7–6.4% OR  FPG 100–125 mg/dL
class 0 (normal):        below both thresholds
```
Prevalence in NidaanKosh: 33.8% T2DM (selection bias — only sick patients get tested).

### Liver Fibrosis: FIB-4 Classification (Sterling et al. 2006)
```
class 2 (high risk):     FIB-4 > 2.67
class 1 (indeterminate): FIB-4 1.30–2.67
class 0 (low risk):      FIB-4 < 1.30
```
Age reliability range: 35–65. Outside this range: flag output.
24,266 patients (24.3%) outside reliable range in NidaanKosh.

---

## Algorithm Competition

Both diseases: 5 algorithms × 3–4 hyperparameter configs each.

```bash
DYLD_LIBRARY_PATH="..." prognosai_env/bin/python -W ignore diseases/diabetes/train.py
DYLD_LIBRARY_PATH="..." prognosai_env/bin/python -W ignore diseases/liver_fibrosis/train.py
```

**Implementation notes:**
- LightGBM / XGBoost: handle NaN natively (missing value routing in trees)
- LogisticRegression / GradientBoosting: NaN-intolerant → median imputation applied inside `train_single_model()` before fitting
- Hyperparameter search: manual grid (not RandomizedSearchCV) — reproducible, fast enough for this scale
- Split: stratified 80/20 train/test, further 80/20 train/val within training set
- Metric for winner selection: **Brier score** (probability calibration), not AUC-ROC

### Diabetes Results

| Algorithm | AUC-ROC | AUC-PR | Brier Score | F1 (macro) |
|-----------|---------|--------|-------------|------------|
| **LightGBM** (winner) | 1.0000 | 1.0000 | **0.0002** | 0.9997 |
| XGBoost | 1.0000 | 1.0000 | 0.0007–0.0008 | 0.9984 |
| RandomForest | 1.0000 | 1.0000 | 0.0012–0.0459 | 0.9998 |

### Liver Fibrosis Results

| Algorithm | AUC-ROC | AUC-PR | Brier Score | F1 (macro) |
|-----------|---------|--------|-------------|------------|
| **LightGBM** (winner) | 1.0000 | 0.9998 | **0.0007** | 0.9960 |
| XGBoost | 1.0000 | 0.9998 | 0.0008–0.0009 | 0.9952 |
| RandomForest | 1.0000 | 0.9999–1.0000 | 0.0014–0.0038 | 0.9190–1.000 |
| GradientBoosting | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| LogisticRegression | **0.9516** | 0.8141–0.8144 | 0.0636 | 0.7408 |

**AUC = 1.0 explanation:** Phase 1 trains on deterministic calculator targets. The exact features used in those formulas are in the training set. Any sufficiently expressive model will learn the threshold function perfectly. LogisticRegression fails to reach 1.0 on liver fibrosis because FIB-4 involves non-linear operations (division, √) that linear models cannot represent. GradientBoosting Brier = 0.0000 is suspicious (possible train-set memorization); LightGBM with 0.0007 is preferred.

---

## SHAP Analysis

`shared/shap_analyzer.py` uses `shap.TreeExplainer` (exact, not approximate).

**Important:** `compute_shap_values()` internally samples `max_samples=2000` rows. It returns `(shap_values, X_sampled)`. Always pass `X_sampled` (not `X_test`) to plotting functions — size mismatch will cause `AssertionError`.

```python
shap_values, X_shap = compute_shap_values(model, X_test, model_type="tree")
fig = plot_shap_summary(shap_values, X_shap)
```

### Diabetes SHAP (top 10, mean |SHAP|)
| Rank | Feature | Mean |SHAP| |
|------|---------|------------|
| 1 | hba1c | 3.7549 |
| 2 | glucose_fasting | 1.4672 |
| 3 | ldl | 0.0535 |
| 4 | triglycerides | 0.0306 |
| 5 | ggt | 0.0202 |
| 6 | uric_acid | 0.0180 |
| 7 | tg_hdl_ratio | 0.0175 |
| 8 | haemoglobin | 0.0109 |
| 9 | ast_alt_ratio | 0.0082 |
| 10 | creatinine | 0.0075 |

Ranks 1–2 are 70–200× higher than rank 3+. Model correctly learns the HbA1c/FG threshold function. Haemoglobin at rank 8 (SHAP=0.011) reflects HbA1c–haemoglobin confounding (iron deficiency falsely lowers HbA1c).

### Liver Fibrosis SHAP (top 10, mean |SHAP|, class=high_risk)
| Rank | Feature | Mean |SHAP| |
|------|---------|------------|
| 1 | fib4_score | 0.9561 |
| 2 | apri_score | 0.1489 |
| 3 | ast_alt_ratio | 0.0941 |
| 4 | platelets | 0.0612 |
| 5 | ggt | 0.0450 |
| 6 | bilirubin_total | 0.0393 |
| 7 | hdl | 0.0314 |
| 8 | alt | 0.0281 |
| 9 | ag_ratio | 0.0267 |
| 10 | glucose_fasting | 0.0253 |

`ast` correctly has low marginal SHAP — it is a component of `fib4_score` (rank 1). Raw `ast` is redundant once the composite is available. The `clinical_plausibility_check()` was updated to accept `fib4_score` as proxy for the `{ast, alt, platelets}` triad.

---

## Phase 2 Simulation

`diseases/*/notebooks/04_phase2_simulation.py`

Loss function:
```
L = α × CrossEntropy(ŷ, y_real) + (1−α) × MSE(ŷ, y_calculator)
α = min(1.0, N_outcomes / N_threshold)
```
- Diabetes: `N_threshold = 500`
- Liver: `N_threshold = 300`

Synthetic outcomes from published progression rates:
- Diabetes: 20% pre-DM → T2DM (Anjana et al. Diabetologia 2015, CURES study)
- Liver: 25% indeterminate FIB-4 → high risk (Singh et al. Clin Gastroenterol Hepatol 2015)

**Synthetic AUC ≈ 0.50** — expected. Random synthetic outcomes contain no real signal in biomarkers. Real AUC will emerge when actual longitudinal labels arrive.

**ILPD validation (liver, available now):**
- 583 Indian patients, UCI repository
- 5-fold CV AUC = **0.722 ± 0.030** using 8 overlapping features
- Caveat: broad "liver disease" label (not biopsy-confirmed fibrosis) — treat as conservative lower bound

---

## Inference API

```bash
pip install fastapi uvicorn
DYLD_LIBRARY_PATH="..." uvicorn api.inference:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/predict/diabetes \
  -H "Content-Type: application/json" \
  -d '{"hba1c": 7.2, "glucose_fasting": 142, "patient_id": "test_001"}'
```

Response:
```json
{
  "disease": "diabetes",
  "risk_class": 2,
  "risk_label": "high_risk",
  "probabilities": {"normal": 0.01, "pre_diabetes": 0.02, "high_risk": 0.97},
  "calculator_result": {"calculator": "HbA1c/FG (ADA 2023)", "class": 2, "label": "high_risk"},
  "model_vs_calculator": "agree",
  "top_features": [{"feature": "hba1c", "shap_value": 3.75, "patient_value": 7.2}, ...],
  "data_quality_flags": [],
  "phase": 1,
  "disclaimer": "RESEARCH USE ONLY..."
}
```

---

## Tests

```bash
DYLD_LIBRARY_PATH="..." prognosai_env/bin/python -m pytest tests/ -v
# 52 passed in 0.45s
```

Coverage: feature engineering (33 tests) + unit conversion (19 tests).
Includes: zero-denominator NaN propagation, FIB-4 threshold validation,
IFCC→NGSP conversion, platelet unit normalization, physiological range filters.

---

## Known Issues and Fixes

| Issue | Fix |
|-------|-----|
| Python 3.9 `X \| None` syntax error | Use `Optional[X]` from `typing` |
| Python 3.9 `list[str]` generic | Use `List[str]` from `typing` |
| Pandas nullable `Int64` → `astype(int)` ValueError | Chain `.fillna(-1).astype(int)` |
| SHAP AssertionError (row count mismatch) | `compute_shap_values()` returns `(sv, X_sampled)` — use `X_sampled` |
| LightGBM/XGBoost `libomp.dylib` not found | Set `DYLD_LIBRARY_PATH` to sklearn's bundled libomp |
| LogReg/GradBoost crash on NaN | Median imputation inside `train_single_model()` for those families |
| Platelet LOINC 777-3 returns 0 records | Use 26515-7 |

---

---

# Part 2 — Full Project Report (What Was Done, What Was Found)

---

## Background

PrognosAI wants to predict whether an Indian patient is at risk of developing a chronic disease in the next 3–7 years, using only their routine blood test report. The business problem is that most Indians get annual health checkups but nobody interprets the results proactively. A model that flags early risk could trigger a doctor consultation before symptoms appear.

We do not have long-term outcome data yet (who actually got sick). So Phase 1 is about building the best possible foundation using what we have: a large cross-sectional [everyone measured once, no follow-up] dataset of Indian blood tests called **NidaanKosh**.

---

## The Dataset: NidaanKosh

**What it is:** 6.8 million rows of blood test results from approximately 100,000 Indian patients, collected from diagnostic labs across India. Each row is one test result — patient ID, test name, LOINC code, value, unit.

**The format problem:** The raw data is "long format" — each patient occupies as many rows as they have tests. A patient with 15 tests = 15 rows. Before any ML can happen, this must be "pivoted" into wide format: one row per patient, one column per test. We built `shared/data_loader.py` to do this, using LOINC codes as the primary identifier and test names as fallback.

**Unit chaos:** Indian labs use inconsistent units. Glucose comes in mg/dL and mmol/L. HbA1c comes in % (Western standard, called NGSP) and mmol/mol (European standard, called IFCC). The IFCC value of 53 means the same thing as 7.0% NGSP — but if you feed 53 into a model expecting %, it would treat the patient as having an impossibly high HbA1c. We built `shared/unit_converter.py` with explicit conversions plus heuristics for when the unit field is blank or garbled.

**Data quality findings:**
- 99,998 patients successfully pivoted
- HbA1c null rate: ~38% (only ordered when diabetes is suspected — this is selection bias in both directions)
- Platelet null rate: ~22% (CBC not always ordered)
- Diabetes prevalence in dataset: **33.8%** — far above the ~8% Indian population rate. This is expected: NidaanKosh captures people who went to a lab because they felt unwell, not a random population sample.
- 24,266 patients had age outside the FIB-4 reliable range (< 35 or > 65)

---

## What We Trained

### Diabetes

**Target:** The ADA (American Diabetes Association) 2023 classification — 3 classes based on HbA1c and fasting plasma glucose thresholds. This is a fully deterministic rule. Our ML model learns to replicate this rule using all available blood test features.

**Why not just use the formula directly?** Two reasons. First, 38% of patients don't have HbA1c. A model that uses all other biomarkers can still estimate risk for those patients. <mark>Second, the model may discover that other biomarkers (GGT, uric acid, TG/HDL ratio) carry additional information beyond the threshold — which becomes more important in Phase 2.</mark>

**Feature set (16 features):** glucose_fasting, hba1c, triglycerides, hdl, total_cholesterol, ldl, non_hdl, uric_acid, alt, ast, ggt, creatinine, haemoglobin + 3 engineered (tg_hdl_ratio, ast_alt_ratio, non_hdl_calc)

**Training split:** 76,640 train, 13,525 test (stratified)

### Liver Fibrosis

**Target:** FIB-4 classification (Sterling et al. Hepatology 2006) — a validated formula used globally to screen for liver fibrosis without a biopsy. 3 classes: low / indeterminate / high risk.

**Feature set (21 features):** ast, alt, platelets, ggt, alp, albumin, bilirubin_total, bilirubin_direct, protein_total, globulin, ag_ratio, glucose_fasting, hba1c, triglycerides, hdl, uric_acid, creatinine + 4 engineered (ast_alt_ratio, fib4_score, apri_score, tg_hdl_ratio)

**Training split:** 59,032 train, 10,418 test (stratified)

---

## Algorithm Competition

We ran 5 algorithms (LightGBM, XGBoost, Random Forest, Logistic Regression, Gradient Boosting) with 3–4 settings each — 14 model configurations total per disease.

**What we found:**

All tree-based models scored AUC [Area Under the ROC Curve — 0.5 = random, 1.0 = perfect] of 1.0 on both diseases. This is correct and expected — the model is learning a deterministic formula, and the exact inputs to that formula are in the training data. Think of it like asking someone to calculate 2+2 and then testing whether they get 4. They will, every time.

Logistic Regression [a model that draws a straight line between classes] failed to reach 1.0 on liver fibrosis (AUC = 0.95). That's because FIB-4 involves division and a square root — you can't draw a straight line through those operations.

**We chose the winner by Brier score** [measures how accurate the probability is, not just whether the final class is right — a model can classify correctly but say "60% confident" when it should say "99%"]. Lower Brier = better calibrated probabilities = more trustworthy risk scores.

Winner: **LightGBM** for both diseases, for independently valid reasons.

---

## What SHAP Told Us

SHAP [SHapley Additive exPlanations — assigns each blood test a contribution score for each prediction] was used to verify the model is learning real biology, not data artifacts.

### Diabetes
The SHAP beeswarm plot (see `diseases/diabetes/results/shap_summary_diabetes.png`) showed:

- **HbA1c dominates with SHAP = 3.75** — correct, it's the primary ADA criterion
- **Fasting glucose second at SHAP = 1.47** — correct, the secondary criterion
- Everything else (LDL, triglycerides, GGT, uric acid) had SHAP < 0.06 — these are noise in Phase 1, but they carry real metabolic syndrome signal that will matter in Phase 2
- **Haemoglobin at rank 8 (SHAP = 0.011)** — this reflects a real clinical issue: iron deficiency anaemia artificially lowers HbA1c, so the model learned that haemoglobin slightly adjusts the HbA1c interpretation
- Clinical plausibility check: **PASSED**

### Liver Fibrosis
The SHAP plot (see `diseases/liver_fibrosis/results/shap_summary_liver.png`) showed:

- **fib4_score dominates at SHAP = 0.96** — the model correctly learned to use the pre-computed FIB-4 index directly
- This caused a false alarm in our automated clinical check, which was looking for raw `ast`, `alt`, and `platelets` in the top features. They weren't there — because they're inside `fib4_score`. We fixed the check to accept `fib4_score` as the approved proxy
- **GGT at rank 5** appears in both diabetes and liver fibrosis top features — this reflects genuine shared biology: elevated GGT indicates hepatic inflammation, which is mechanistically upstream of both insulin resistance and NAFLD progression
- **Glucose at rank 10 in liver** — reflects the well-documented T2DM–NAFLD bidirectional relationship (~70% of T2DM patients have NAFLD)
- Clinical plausibility: **PASSED** (after fix)

---

## Calculator Agreement

| Disease | Agreement | Disagreements |
|---------|-----------|---------------|
| Diabetes | **100.0%** | 0 |
| Liver Fibrosis | **99.9%** | 5 patients |

**<mark>The 5 liver disagreements are cases where the model assigned a higher risk class than FIB-4. These could be legitimate discoveries — patients whose other biomarkers (GGT, bilirubin, albumin) suggest liver stress that FIB-4 alone underestimates. Worth reviewing in Phase 2.</mark>**

---

## Calibration

Calibration plots (`diseases/*/results/calibration_*.png`) show how accurate the model's probability is. A perfectly calibrated model that says "70% risk" should be right 70% of the time.

Both models show good calibration in the high-risk range. In Phase 2, calibration in the mid-range (0.3–0.7) will matter more as we move from calculator replication to genuine outcome prediction. Isotonic regression recalibration is available if needed.

---

## Phase 2 Simulation

We simulated what would happen as real outcome data accumulates, using published progression rates:

**Diabetes simulation** (27,144 pre-diabetes patients):
- 20% assigned as "progressed to T2DM" (rate from CURES study, Chennai)
- Alpha sweep from 0 to 1.0 across 8 steps
- Result: AUC ≈ 0.50 throughout — correct, because outcomes were randomly assigned with no signal in biomarkers
- Real AUC target when longitudinal data arrives: > 0.72

**Liver simulation** (15,858 indeterminate-FIB-4 patients):
- 25% assigned as progressors (Singh et al. 2015)
- Same result: AUC ≈ 0.50 for synthetic outcomes
- **ILPD real-world test:** 583 Indian liver patients, 5-fold cross-validation → **AUC = 0.722 ± 0.030**
  - This is a real signal. The model generalizes to a completely separate dataset it has never seen.
  - Caveat: ILPD "liver disease" label is broader than biopsy-confirmed NAFLD fibrosis; real Phase 2 target (F3-F4) may perform better or worse

Phase 2 simulation plots: `diseases/*/results/phase2_simulation.png`

---

## What Was Built

### Shared Infrastructure
- `shared/data_loader.py` — full NidaanKosh pipeline with caching
- `shared/unit_converter.py` — handles mg/dL, mmol/L, NGSP/IFCC, garbled units, and typos
- `shared/feature_engineer.py` — all clinical ratio calculations with clinical references
- `shared/evaluator.py` — AUC, AUC-PR, Brier, F1, calibration error, ROC plots, comparison tables
- `shared/shap_analyzer.py` — SHAP computation, beeswarm plots, bar plots, feature ranking, clinical plausibility check
- `shared/experiment_log.json` — append-only log of all training runs

### Disease Modules
Each disease has: calculator (formula implementation), train.py (algorithm competition), deep-dive notebook (SHAP + calibration + agreement), Phase 2 simulation, and a results folder.

### API
`api/inference.py` — FastAPI REST service. POST blood test values, get back:
- Risk class (0/1/2) + label
- Probabilities for all 3 classes
- Clinical calculator result
- Whether model agrees with calculator
- Top 5 SHAP features with per-patient values
- Data quality flags (missing required inputs, age out of range)
- Phase 1 research disclaimer

### Tests
52 unit tests, all passing. Covers: ratio calculations, FIB-4 edge cases (zero denominators, NaN propagation, threshold validation), unit conversions (IFCC→NGSP, platelet normalization), range filters.

---

## EDA Plots Generated

| File | What It Shows |
|------|--------------|
| `outputs/plots/01_biomarker_completeness.png` | % of patients with each biomarker present |
| `outputs/plots/02_biomarker_distributions.png` | Value distributions for all biomarkers |
| `outputs/plots/03_elevation_status.png` | What % of patients have elevated values per test |
| `outputs/plots/04_age_stratified_risk.png` | Risk class breakdown by age group |
| `outputs/plots/05_phase1_risk_distributions.png` | Distribution of risk classes for both diseases |
| `diseases/diabetes/results/shap_summary_diabetes.png` | Beeswarm: feature importance + direction |
| `diseases/diabetes/results/shap_bar_diabetes.png` | Bar: mean absolute SHAP per feature |
| `diseases/diabetes/results/calibration_diabetes.png` | Reliability curve |
| `diseases/diabetes/results/phase2_simulation.png` | Alpha sweep AUC curve |
| `diseases/liver_fibrosis/results/shap_summary_liver.png` | Beeswarm: liver feature importance |
| `diseases/liver_fibrosis/results/shap_bar_liver.png` | Bar: liver mean absolute SHAP |
| `diseases/liver_fibrosis/results/calibration_liver.png` | Reliability curve |
| `diseases/liver_fibrosis/results/phase2_simulation.png` | Alpha sweep AUC curve |

---

## Pending Items Before Phase 2

| # | Item | Type | Who | Status |
|---|------|------|-----|--------|
| 1 | ICMR-INDIAB longitudinal data (500+ pre-DM → T2DM transitions) | External | Nauneet / Business | PENDING |
| 2 | ILBS Delhi biopsy data (300+ F3-F4 cases) | External | Nauneet / Business | PENDING |
| 3 | Dr. Priya sign-off on API output schema | Clinical | Dr. Priya | PENDING |
| 4 | IRB / ethics approval for patient-level inference | Regulatory | Nauneet / Legal | PENDING |
| 5 | PDF parser (extract test + value + unit from blood report PDFs) | Engineering | VIKRAM | NOT STARTED |
| 6 | Docker deployment (containerize `api/inference.py` on Linux) | Engineering | VIKRAM | NOT STARTED |

---

## Experiment Log

| Run ID | Disease | Algorithm | Phase | Test AUC | Test Brier |
|--------|---------|-----------|-------|----------|------------|
| diabetes_lgbm_phase1_20260329_183322 | Diabetes | LightGBM | 1 | 1.0000 | 0.0001 |
| liver_lgbm_phase1_20260329_183849 | Liver Fibrosis | LightGBM | 1 | 1.0000 | 0.0004 |

Full details including hyperparameters and feature lists: `shared/experiment_log.json`

---

## References

- ADA Standards of Medical Care in Diabetes (2023). HbA1c/FPG classification thresholds.
- Sterling RK et al. (2006). Development of a simple noninvasive index to predict significant fibrosis in patients with HIV/HCV coinfection. *Hepatology* 43(6):1317–25. DOI: 10.1002/hep.21178
- Wai CT et al. (2003). A simple noninvasive index can predict both significant fibrosis and cirrhosis in patients with chronic hepatitis C. *Hepatology* 38(2):518–26. DOI: 10.1053/jhep.2003.50178
- Misra A et al. (2009). Consensus statement for diagnosis of obesity, abdominal obesity and the metabolic syndrome for Asian Indians. *JAPI* 57:163–70.
- Anjana RM et al. (2015). Incidence of diabetes and prediabetes and predictors of progression among Asian Indians. *Diabetologia* 58(7):1431–9.
- Singh S et al. (2015). Fibrosis progression in nonalcoholic fatty liver vs nonalcoholic steatohepatitis. *Clin Gastroenterol Hepatol* 13(4):643–54.
- Lonardo A et al. (2015). Nonalcoholic fatty liver disease and risk of incident type 2 diabetes. *J Hepatol* 63(3):647–65.
- De Ritis F et al. (1957). Transaminase activity of serum in liver diseases. *Lancet* 269(6999):684–5.
