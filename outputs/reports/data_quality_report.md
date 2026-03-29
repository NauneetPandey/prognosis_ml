# NidaanKosh Data Quality Report
**Generated:** 2026-03-29 | **Dataset:** eka-care/NidaanKosh-v2

## Summary

| Metric | Value |
|--------|-------|
| Total patients | 99,998 |
| Biomarker columns extracted | 21 |
| Age mean ± std | 47.8 ± 14.9 yr |
| Age range | 17 – 105 yr |
| Gender (M/F) | 57,346 / 42,652 (57% / 43%) |

## Feature Availability

| Feature | Availability | Notes |
|---------|-------------|-------|
| haemoglobin | 99.7% | ✅ |
| total_cholesterol | 99.5% | ✅ |
| triglycerides | 97.3% | ✅ |
| hdl | 96.0% | ✅ |
| ldl | 95.3% | ✅ |
| creatinine | 93.2% | ✅ |
| alt | 89.1% | ✅ |
| ast | 86.3% | ✅ |
| uric_acid | 84.2% | ✅ |
| bilirubin_total | 83.1% | ✅ |
| albumin | 82.8% | ✅ |
| protein_total | 82.3% | ✅ |
| bilirubin_direct | 82.1% | ✅ |
| ag_ratio | 80.6% | ✅ |
| alp | 80.1% | ✅ |
| non_hdl | 78.4% | ✅ |
| platelets | 76.9% | ✅ (LOINC 26515-7, not 777-3) |
| hba1c | 74.5% | ✅ |
| ggt | 69.4% | ⚠ Moderate availability |
| globulin | 66.7% | ⚠ Moderate availability |
| glucose_fasting | 66.4% | ⚠ Moderate availability |

## Value Ranges

| Biomarker | n | p5 | Median | p95 | Max |
|-----------|---|----|----|-----|-----|
| hba1c (%) | 74,456 | 4.9 | 6.0 | 10.3 | 19.9 |
| glucose_fasting (mg/dL) | 66,350 | 77 | 98 | 216 | 743 |
| ast (U/L) | 86,344 | 14 | 23.8 | 54.5 | 2,871 |
| alt (U/L) | 89,135 | 10.9 | 24.0 | 74.4 | 3,105 |
| platelets (thou/µL) | 76,910 | 141 | 251 | 399 | 1,196 |
| triglycerides (mg/dL) | 97,265 | 61.7 | 133.7 | 333 | 2,781 |
| hdl (mg/dL) | 96,048 | 29 | 43.4 | 64 | 196 |
| creatinine (mg/dL) | 93,184 | 0.52 | 0.80 | 1.30 | 19.4 |

## Phase 1 Label Generation

### Diabetes (HbA1c/FG Classification)

| Class | Count | % |
|-------|-------|---|
| Normal | 32,564 | 36.1% |
| Pre-diabetes | 27,154 | 30.1% |
| Diabetes | 30,447 | 33.8% |
| **Total labeled** | **90,165** | |

⚠️ **Selection bias:** 33.8% diabetes prevalence is ~10x the Indian population estimate (~7.8% per IDF 2021). This is because NidaanKosh contains people who sought testing — not a random population sample. **Do NOT report this as prevalence.**

### Liver Fibrosis (FIB-4 Classification)

| Class | Count | % |
|-------|-------|---|
| Low risk (FIB-4 <1.30) | 50,656 | 72.9% |
| Indeterminate (1.30–2.67) | 15,858 | 22.8% |
| High risk (FIB-4 >2.67) | 2,936 | 4.2% |
| **Total labeled** | **69,450** | |

⚠️ **Age warnings:** 24,266 patients (35%) outside FIB-4's reliable age range (<35 or >65). Consider age-stratified analysis.

## Data Quality Issues Found

1. **Glucose unit variants:** NidaanKosh has typos ('mg / dl', 'mgs/dl', 'mg%') — handled by fuzzy unit matching in unit_converter.py
2. **None/null units:** Some rows have null unit strings — heuristic range check applied
3. **HbA1c in mmol/mol:** ~2,469 records — IFCC→NGSP conversion applied
4. **Platelet LOINC:** LOINC 777-3 returns 0 records. Using 26515-7 instead (confirmed correct)

## Go/No-Go: STEP 1 (EDA)

- ✅ Diabetes: 90,165 labeled patients — sufficient for training
- ✅ Liver: 69,450 labeled patients — sufficient
- ✅ Class imbalance manageable (no class <4%)
- ✅ All primary features available in >74% of patients
- ✅ LightGBM handles missing values natively (no imputation needed)

**Proceed to STEP 1 (EDA notebooks).**
