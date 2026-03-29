"""
PrognosAI Inference API — FastAPI wrapper for Phase 1 ML models.

Endpoints:
  POST /predict/diabetes        — HbA1c/FG-based risk classification
  POST /predict/liver_fibrosis  — FIB-4-based risk classification
  GET  /health                  — liveness check
  GET  /models                  — loaded model info

Usage:
  uvicorn api.inference:app --host 0.0.0.0 --port 8000

NOTE: Phase 1 models replicate clinical calculators. NOT validated for outcome prediction.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, List

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator

# Add project root to path so shared/ imports work
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.unit_converter import convert_value, apply_range_filters
from shared.feature_engineer import add_engineered_features, get_feature_list
from diseases.diabetes.calculator import classify_diabetes_status
from diseases.liver_fibrosis.calculator import compute_fib4, classify_fib4

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODELS_DIR = Path(__file__).parent.parent / "diseases"

_REGISTRY: Dict[str, dict] = {}


def _load_models():
    """Load all available Phase 1 models at startup."""
    for disease in ("diabetes", "liver_fibrosis"):
        model_dir = MODELS_DIR / disease / "models"
        candidates = sorted(model_dir.glob("*.joblib"), reverse=True)  # latest first
        if candidates:
            model_path = candidates[0]
            _REGISTRY[disease] = {
                "model": joblib.load(model_path),
                "path": str(model_path),
                "feature_list": get_feature_list(disease, include_engineered=True),
            }
            logger.info("Loaded %s model: %s", disease, model_path.name)
        else:
            logger.warning("No model found for %s at %s", disease, model_dir)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class BiomarkerInput(BaseModel):
    """
    Raw biomarker values as reported in blood test. Units must be canonical
    (mg/dL for glucose, % for HbA1c, U/L for enzymes, g/dL for albumin, etc.)
    or specify via separate units fields in future versions.

    All fields are optional — missing values are handled as NaN by the model.
    """
    patient_id: Optional[str] = Field(None, description="Patient identifier (not stored)")
    age: Optional[float] = Field(None, ge=0, le=120)
    gender: Optional[str] = Field(None, description="M / F")

    # Glucose / HbA1c
    glucose_fasting: Optional[float] = Field(None, ge=10, le=1000, description="mg/dL")
    hba1c: Optional[float] = Field(None, ge=2, le=20, description="% NGSP")

    # Lipids
    triglycerides: Optional[float] = Field(None, ge=10, le=3000, description="mg/dL")
    hdl: Optional[float] = Field(None, ge=5, le=200, description="mg/dL")
    ldl: Optional[float] = Field(None, ge=5, le=500, description="mg/dL")
    total_cholesterol: Optional[float] = Field(None, ge=50, le=700, description="mg/dL")
    non_hdl: Optional[float] = Field(None, ge=10, le=600, description="mg/dL")

    # Liver enzymes
    ast: Optional[float] = Field(None, ge=1, le=5000, description="U/L")
    alt: Optional[float] = Field(None, ge=1, le=5000, description="U/L")
    ggt: Optional[float] = Field(None, ge=1, le=5000, description="U/L")
    alp: Optional[float] = Field(None, ge=10, le=5000, description="U/L")

    # Liver function
    albumin: Optional[float] = Field(None, ge=0.5, le=10, description="g/dL")
    bilirubin_total: Optional[float] = Field(None, ge=0.1, le=50, description="mg/dL")
    bilirubin_direct: Optional[float] = Field(None, ge=0.0, le=30, description="mg/dL")
    protein_total: Optional[float] = Field(None, ge=1, le=15, description="g/dL")
    globulin: Optional[float] = Field(None, ge=0.5, le=10, description="g/dL")
    ag_ratio: Optional[float] = Field(None, ge=0.1, le=10)

    # CBC
    haemoglobin: Optional[float] = Field(None, ge=3, le=25, description="g/dL")
    platelets: Optional[float] = Field(None, ge=10, le=1500, description="thou/µL")

    # Metabolic
    uric_acid: Optional[float] = Field(None, ge=0.5, le=20, description="mg/dL")
    creatinine: Optional[float] = Field(None, ge=0.1, le=30, description="mg/dL")

    @validator("gender")
    def normalize_gender(cls, v):
        if v is not None:
            return v.upper().strip()[0] if v.strip() else None
        return v


class RiskPrediction(BaseModel):
    disease: str
    patient_id: Optional[str]
    risk_class: int
    risk_label: str
    probabilities: Dict[str, float]
    calculator_result: dict
    model_vs_calculator: str
    top_features: List[dict]
    data_quality_flags: List[str]
    phase: int = 1
    disclaimer: str = (
        "RESEARCH USE ONLY. Phase 1 model replicates clinical calculators. "
        "NOT validated for outcome prediction."
    )


# ---------------------------------------------------------------------------
# Core inference logic
# ---------------------------------------------------------------------------

_DIABETES_LABELS = {0: "normal", 1: "pre_diabetes", 2: "high_risk"}
_LIVER_LABELS = {0: "low_risk", 1: "indeterminate", 2: "high_risk"}


def _biomarker_to_df(inp: BiomarkerInput) -> pd.DataFrame:
    """Convert BiomarkerInput to a single-row DataFrame."""
    data = inp.dict(exclude={"patient_id", "gender"})
    # age stays in
    return pd.DataFrame([data])


def _get_top_shap_features(model, X: pd.DataFrame, feature_names: List[str], class_idx: int = 1) -> List[dict]:
    """Compute SHAP values for a single row. Returns top 5 features."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer(X)
        vals = sv.values
        if vals.ndim == 3:
            vals = vals[:, :, class_idx]
        top_idx = np.argsort(np.abs(vals[0]))[::-1][:5]
        return [
            {
                "feature": feature_names[i],
                "shap_value": round(float(vals[0][i]), 4),
                "patient_value": round(float(X.iloc[0, i]), 4) if not pd.isna(X.iloc[0, i]) else None,
            }
            for i in top_idx
        ]
    except Exception as e:
        logger.warning("SHAP failed for single-row inference: %s", e)
        return []


def predict_diabetes(inp: BiomarkerInput) -> RiskPrediction:
    if "diabetes" not in _REGISTRY:
        raise HTTPException(status_code=503, detail="Diabetes model not loaded")

    reg = _REGISTRY["diabetes"]
    model = reg["model"]
    feature_list = reg["feature_list"]

    df = _biomarker_to_df(inp)
    df = add_engineered_features(df, disease="diabetes")

    flags = []
    if pd.isna(df.get("hba1c", pd.Series([np.nan]))[0]) and pd.isna(df.get("glucose_fasting", pd.Series([np.nan]))[0]):
        flags.append("MISSING hba1c AND glucose_fasting — prediction is not clinically valid")

    # Align features
    for col in feature_list:
        if col not in df.columns:
            df[col] = np.nan
    X = df[feature_list]

    proba = model.predict_proba(X)[0]
    risk_class = int(np.argmax(proba))
    probabilities = {_DIABETES_LABELS[i]: round(float(p), 4) for i, p in enumerate(proba)}

    # Calculator comparison
    hba1c_val = inp.hba1c
    fg_val = inp.glucose_fasting
    calc_class = classify_diabetes_status(hba1c_val, fg_val)
    calc_result = {
        "calculator": "HbA1c/FG (ADA 2023)",
        "class": calc_class,
        "label": _DIABETES_LABELS.get(calc_class, "unknown") if calc_class is not None else "insufficient_data",
    }
    agreement = "agree" if calc_class == risk_class else ("model_higher" if risk_class > calc_class else "calculator_higher")
    if calc_class is None:
        agreement = "calculator_unavailable"

    top_features = _get_top_shap_features(model, X, feature_list, class_idx=2)

    return RiskPrediction(
        disease="diabetes",
        patient_id=inp.patient_id,
        risk_class=risk_class,
        risk_label=_DIABETES_LABELS[risk_class],
        probabilities=probabilities,
        calculator_result=calc_result,
        model_vs_calculator=agreement,
        top_features=top_features,
        data_quality_flags=flags,
    )


def predict_liver(inp: BiomarkerInput) -> RiskPrediction:
    if "liver_fibrosis" not in _REGISTRY:
        raise HTTPException(status_code=503, detail="Liver fibrosis model not loaded")

    reg = _REGISTRY["liver_fibrosis"]
    model = reg["model"]
    feature_list = reg["feature_list"]

    df = _biomarker_to_df(inp)
    df = add_engineered_features(df, disease="liver_fibrosis")

    flags = []
    if inp.age is not None and (inp.age < 35 or inp.age > 65):
        flags.append(f"FIB-4 unreliable for age {inp.age} (reliable range: 35–65)")

    fib4_components = [inp.age, inp.ast, inp.alt, inp.platelets]
    if any(v is None for v in fib4_components):
        flags.append("Missing one or more FIB-4 components (age, ast, alt, platelets) — FIB-4 calculator unavailable")

    for col in feature_list:
        if col not in df.columns:
            df[col] = np.nan
    X = df[feature_list]

    proba = model.predict_proba(X)[0]
    risk_class = int(np.argmax(proba))
    probabilities = {_LIVER_LABELS[i]: round(float(p), 4) for i, p in enumerate(proba)}

    # Calculator comparison
    fib4_score = None
    calc_class = None
    if all(v is not None for v in fib4_components):
        fib4_score = compute_fib4(inp.age, inp.ast, inp.alt, inp.platelets)
        calc_class = classify_fib4(fib4_score, inp.age) if fib4_score is not None else None
    calc_result = {
        "calculator": "FIB-4 (Sterling 2006)",
        "fib4_score": round(float(fib4_score), 3) if fib4_score is not None else None,
        "class": calc_class,
        "label": _LIVER_LABELS.get(calc_class, "unknown") if calc_class is not None else "insufficient_data",
    }
    agreement = "agree" if calc_class == risk_class else ("model_higher" if (calc_class is not None and risk_class > calc_class) else "calculator_higher")
    if calc_class is None:
        agreement = "calculator_unavailable"

    top_features = _get_top_shap_features(model, X, feature_list, class_idx=2)

    return RiskPrediction(
        disease="liver_fibrosis",
        patient_id=inp.patient_id,
        risk_class=risk_class,
        risk_label=_LIVER_LABELS[risk_class],
        probabilities=probabilities,
        calculator_result=calc_result,
        model_vs_calculator=agreement,
        top_features=top_features,
        data_quality_flags=flags,
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PrognosAI Inference API",
    description="Phase 1 ML models for diabetes and liver fibrosis risk from Indian blood tests.",
    version="0.1.0",
)


@app.on_event("startup")
def startup_event():
    _load_models()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": list(_REGISTRY.keys()),
    }


@app.get("/models")
def models_info():
    return {
        disease: {
            "path": info["path"],
            "n_features": len(info["feature_list"]),
            "features": info["feature_list"],
        }
        for disease, info in _REGISTRY.items()
    }


@app.post("/predict/diabetes", response_model=RiskPrediction)
def predict_diabetes_endpoint(inp: BiomarkerInput):
    return predict_diabetes(inp)


@app.post("/predict/liver_fibrosis", response_model=RiskPrediction)
def predict_liver_endpoint(inp: BiomarkerInput):
    return predict_liver(inp)
