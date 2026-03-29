# PrognosAI ML — Claude Code Context

This file is loaded automatically by Claude Code at the start of every session.
Read this before doing anything. It contains everything needed to pick up and continue.

---

## What This Project Is

PrognosAI is a preventive health AI for Indian patients. The ML pipeline predicts
3–7 year risk of chronic diseases from routine blood test reports.

**Current scope:** Diabetes T2DM + Liver Fibrosis (NAFLD/NASH)
**Phase:** Phase 1 COMPLETE. Phase 2 blocked on outcome data (see Pending Items below).

---

## Environment Setup (macOS — critical)

LightGBM and XGBoost require OpenMP. No Homebrew on this machine. Use:

```bash
export DYLD_LIBRARY_PATH="prognosai_env/lib/python3.9/site-packages/sklearn/.dylibs"
```

Always prefix Python commands:
```bash
DYLD_LIBRARY_PATH="prognosai_env/lib/python3.9/site-packages/sklearn/.dylibs" prognosai_env/bin/python -W ignore <script>
```

Python version: **3.9** — use `Optional[X]`, `List[str]`, `Dict[str,...]` from `typing`. No `X | None` union syntax.

Run tests:
```bash
DYLD_LIBRARY_PATH="prognosai_env/lib/python3.9/site-packages/sklearn/.dylibs" prognosai_env/bin/python -m pytest tests/ -v
```

---

## Data

**NidaanKosh** — Indian blood test dataset (proprietary, not in git)
- Location: `data/nidaankosh/*.parquet`
- Format: long (one row per test result), ~6.8M rows, ~100K patients
- Pivot to wide: `shared/data_loader.py: load_wide()`
- Cache: `outputs/nidaankosh_wide_v2.parquet` (already exists — use this, don't re-pivot)
- LOINC is primary key for test identification; test_name is fallback
- Known issue: platelet LOINC in docs is wrong; correct code is **26515-7**

**ILPD** — External validation dataset (583 Indian liver patients)
- Location: `data/external/ilpd.csv`
- Label: "liver disease" (binary, broad — not fibrosis-specific)

---

## Architecture

Two diseases, each fully independent:

```
NidaanKosh parquet
  → shared/data_loader.py (pivot long→wide)
  → shared/unit_converter.py (canonical units)
  → shared/feature_engineer.py (FIB-4, APRI, TG/HDL ratio, etc.)
  → diseases/<disease>/train.py (algorithm competition: LGBM/XGB/RF/LR/GB)
  → diseases/<disease>/models/*.joblib (saved Phase 1 winner)
  → diseases/<disease>/notebooks/03_best_model_deep_dive.py (SHAP, calibration)
  → diseases/<disease>/notebooks/04_phase2_simulation.py (alpha-sweep simulation)
  → api/inference.py (FastAPI REST endpoint)
```

**Both winners: LightGBM** (selected by Brier score, independently valid reasons)

---

## Phase 1 Results

| Disease | Model File | Test AUC | Test Brier | Calculator Agreement |
|---------|-----------|----------|------------|---------------------|
| Diabetes T2DM | `diseases/diabetes/models/diabetes_lgbm_phase1_20260329_183322.joblib` | 1.0000 | 0.0001 | 100.0% |
| Liver Fibrosis | `diseases/liver_fibrosis/models/liver_fibrosis_lgbm_phase1_20260329_183849.joblib` | 1.0000 | 0.0004 | 99.9% |

**AUC = 1.0 is expected and correct in Phase 1.** The model learns to replicate a
deterministic threshold function (HbA1c/FG for diabetes; FIB-4 for liver fibrosis)
using the exact features those formulas use. This is not overfitting — it validates
the pipeline. If AUC < 0.99, there is a pipeline bug.

---

## Key Clinical Formulas

**Diabetes target** — ADA 2023 classification:
- HbA1c ≥ 6.5% OR FPG ≥ 126 mg/dL → class 2 (T2DM)
- HbA1c 5.7–6.4% OR FPG 100–125 mg/dL → class 1 (pre-diabetes)
- Below → class 0 (normal)

**Liver Fibrosis target** — FIB-4 (Sterling et al. Hepatology 2006):
- `(age × AST) / (platelets × √ALT)`
- < 1.30 → class 0 (low risk)
- 1.30–2.67 → class 1 (indeterminate)
- > 2.67 → class 2 (high risk)
- Unreliable for age < 35 or > 65 — flag this in output

**Phase 2 loss:** `L = α × CrossEntropy(model, real_outcome) + (1-α) × MSE(model, calculator)`
- `α = min(1.0, N_outcomes / threshold)` — diabetes threshold = 500, liver = 300

---

## SHAP Findings (critical for Dr. Priya review)

**Diabetes:** hba1c (SHAP=3.75) and glucose_fasting (SHAP=1.47) dominate — correct.
Everything else < 0.06. Clinical plausibility: **PASSED**.

**Liver fibrosis:** fib4_score (SHAP=0.96) dominates — correct. Raw ast/alt/platelets
have low marginal SHAP because fib4_score already encodes them. This is NOT a bug.
The `clinical_plausibility_check()` in `shared/shap_analyzer.py` was updated to accept
fib4_score as the required feature instead of ast/alt/platelets directly.

---

## Known Bugs Fixed (do not reintroduce)

1. **Python 3.9 type syntax** — use `Optional[X]` not `X | None`; `List[str]` not `list[str]`
2. **Nullable Int64 to int** — always `.fillna(-1).astype(int)` before int comparison
3. **SHAP row mismatch** — `compute_shap_values()` returns `(shap_values, X_sampled)` tuple;
   always pass `X_sampled` (not the full X_test) to plotting functions
4. **NaN in LogReg/GradientBoosting** — fill with column median before passing to these
5. **Platelet LOINC** — use 26515-7, not 777-3

---

## Pending Items (Phase 2 Blockers)

**External / business (cannot unblock in code):**
1. ICMR-INDIAB MoU — 500+ diabetes progressions (pre-DM → T2DM). Contact MDRF-CURES.
2. ILBS Delhi biopsy data — 300+ F3-F4 liver fibrosis cases. Contact ilbs.in.
3. Dr. Priya clinical sign-off on API output schema.
4. IRB / ethics approval for patient-level inference.

**Engineering (can build now):**
5. PDF parser — extract test name + value + unit from blood report PDFs. (VIKRAM)
6. Docker deployment — `api/inference.py` ready; needs containerization on Linux.

---

## Experiment Log

All training runs: `shared/experiment_log.json`
Append-only. Never delete entries.

| Run ID | Disease | AUC | Brier |
|--------|---------|-----|-------|
| diabetes_lgbm_phase1_20260329_183322 | Diabetes | 1.0 | 0.0001 |
| liver_lgbm_phase1_20260329_183849 | Liver Fibrosis | 1.0 | 0.0004 |

---

## User

Nauneet Pandey (CEO). Direct communication style. Flags scope drift immediately.
Do not over-explain. Put ML terms in brackets when explaining to him.
