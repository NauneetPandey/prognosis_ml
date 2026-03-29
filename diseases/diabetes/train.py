"""
Diabetes model training pipeline.

Supports:
  - Phase 1: Knowledge distillation (replicate HbA1c/FG classification)
  - Phase 2: Outcome fine-tuning with alpha-weighted loss (when outcome data available)
  - Algorithm comparison loop: LightGBM, XGBoost, LogReg, RF, GradientBoosting

Usage:
  python diseases/diabetes/train.py --phase 1 --algorithm all
  python diseases/diabetes/train.py --phase 1 --algorithm lgbm
"""

import argparse
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

# Shared
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.evaluator import evaluate_classifier, make_comparison_table
from shared.shap_analyzer import compute_shap_values, get_top_features
from diseases.diabetes.data_prep import load_diabetes_data, prepare_for_training, get_X_y

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CONFIG_PATH = Path(__file__).parent / "config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

MODELS_DIR = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"
EXPERIMENT_LOG = Path(__file__).parent.parent.parent / "shared" / "experiment_log.json"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def get_lgbm(params: Optional[dict] = None):
    if not LGBM_AVAILABLE:
        raise ImportError("lightgbm not installed. Run: pip install lightgbm")
    default = {
        "n_estimators": 300,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        default.update(params)
    return lgb.LGBMClassifier(**default)


def get_xgb(params: Optional[dict] = None):
    if not XGB_AVAILABLE:
        raise ImportError("xgboost not installed. Run: pip install xgboost")
    default = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "use_label_encoder": False,
        "eval_metric": "mlogloss",
        "objective": "multi:softprob",
        "num_class": 3,
        "n_jobs": -1,
        "random_state": 42,
        "verbosity": 0,
    }
    if params:
        default.update(params)
    return xgb.XGBClassifier(**default)


def get_logistic_regression(params: Optional[dict] = None):
    default = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "saga",
        "max_iter": 1000,
        "multi_class": "multinomial",
        "n_jobs": -1,
        "random_state": 42,
    }
    if params:
        default.update(params)
    return LogisticRegression(**default)


def get_random_forest(params: Optional[dict] = None):
    default = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 10,
        "n_jobs": -1,
        "random_state": 42,
    }
    if params:
        default.update(params)
    return RandomForestClassifier(**default)


def get_gradient_boosting(params: Optional[dict] = None):
    default = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "random_state": 42,
    }
    if params:
        default.update(params)
    return GradientBoostingClassifier(**default)


ALGORITHM_MAP = {
    "lgbm": ("LightGBM", get_lgbm),
    "xgb": ("XGBoost", get_xgb),
    "lr": ("LogisticRegression", get_logistic_regression),
    "rf": ("RandomForest", get_random_forest),
    "gb": ("GradientBoosting", get_gradient_boosting),
}


# ---------------------------------------------------------------------------
# Hyperparameter grids
# ---------------------------------------------------------------------------

PARAM_GRIDS = {
    "lgbm": [
        {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 200},
        {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300},
        {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 500},
        {"num_leaves": 31, "learning_rate": 0.01, "n_estimators": 500, "min_child_samples": 50},
    ],
    "xgb": [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 300},
        {"max_depth": 7, "learning_rate": 0.03, "n_estimators": 400},
    ],
    "lr": [
        {"C": 0.01, "penalty": "l2"},
        {"C": 0.1, "penalty": "l2"},
        {"C": 1.0, "penalty": "l2"},
        {"C": 10.0, "penalty": "l2"},
        {"C": 1.0, "penalty": "l1", "solver": "saga"},
    ],
    "rf": [
        {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 20},
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 10},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5},
    ],
    "gb": [
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05},
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.03},
    ],
}


# ---------------------------------------------------------------------------
# Core training functions
# ---------------------------------------------------------------------------

def train_single_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    algorithm_name: str,
    params: dict,
    feature_cols: List[str],
    n_classes: int = 3,
) -> dict:
    """
    Train one model with given params, evaluate on val set, return metrics dict.
    """
    start = time.time()

    # Impute NaN for sklearn models that don't support missing values natively
    nan_intolerant = ("LogisticRegression", "GradientBoosting")
    if any(t in algorithm_name for t in nan_intolerant):
        X_train = X_train.fillna(X_train.median())
        X_val   = X_val.fillna(X_train.median())

    # Fit
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    # Predict
    y_prob = model.predict_proba(X_val)
    y_pred = model.predict(X_val)

    # Evaluate
    metrics = evaluate_classifier(
        y_val.values, y_prob, y_pred,
        label=algorithm_name, n_classes=n_classes
    )
    metrics["training_time_seconds"] = round(elapsed, 2)
    metrics["hyperparameters"] = params

    return metrics, model


def run_algorithm_comparison(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    feature_cols: List[str],
    algorithms: List[str] = None,
    n_classes: int = 3,
    target_col: str = "diabetes_status",
) -> List[dict]:
    """
    Run all algorithm candidates with their hyperparameter grids.
    Returns list of all run metrics, sorted by val AUC-ROC.
    """
    if algorithms is None:
        algorithms = list(ALGORITHM_MAP.keys())

    X_train, y_train = get_X_y(df_train, feature_cols, target_col)
    X_val, y_val = get_X_y(df_val, feature_cols, target_col)

    all_results = []

    for alg_key in algorithms:
        if alg_key not in ALGORITHM_MAP:
            logger.warning("Unknown algorithm key: %s — skipping", alg_key)
            continue

        alg_name, model_factory = ALGORITHM_MAP[alg_key]

        # Check availability
        if alg_key == "lgbm" and not LGBM_AVAILABLE:
            logger.warning("LightGBM not installed — skipping")
            continue
        if alg_key == "xgb" and not XGB_AVAILABLE:
            logger.warning("XGBoost not installed — skipping")
            continue

        logger.info("=== %s ===", alg_name)
        param_grid = PARAM_GRIDS.get(alg_key, [{}])
        best_auc = -1
        best_result = None

        for i, params in enumerate(param_grid):
            try:
                model = model_factory(params)
                result, _ = train_single_model(
                    model, X_train, y_train, X_val, y_val,
                    f"{alg_name}_params{i}", params, feature_cols, n_classes
                )
                result["algorithm"] = alg_name
                result["algorithm_key"] = alg_key
                all_results.append(result)

                if (result.get("auc_roc") or 0) > best_auc:
                    best_auc = result.get("auc_roc") or 0
                    best_result = result

                logger.info("  params%d: AUC=%.4f, F1=%.4f, time=%.1fs",
                            i, result.get("auc_roc", 0), result.get("f1_macro", 0),
                            result.get("training_time_seconds", 0))
            except Exception as e:
                logger.error("  %s params%d failed: %s", alg_name, i, e)

        if best_result:
            logger.info("Best %s: AUC=%.4f with params=%s",
                        alg_name, best_auc, best_result.get("hyperparameters"))

    # Sort by AUC-ROC
    all_results.sort(key=lambda x: x.get("auc_roc") or 0, reverse=True)
    return all_results


def train_final_model(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: List[str],
    best_algorithm: str,
    best_params: dict,
    target_col: str = "diabetes_status",
    n_classes: int = 3,
) -> Tuple:
    """
    Retrain best algorithm on train+val, evaluate on held-out test set.
    This is the FINAL evaluation — only done once.
    """
    from diseases.diabetes.data_prep import get_X_y

    alg_name, model_factory = ALGORITHM_MAP[best_algorithm]

    # Combine train + val for final training
    df_trainval = pd.concat([df_train, df_val], ignore_index=True)
    X_trainval, y_trainval = get_X_y(df_trainval, feature_cols, target_col)
    X_test, y_test = get_X_y(df_test, feature_cols, target_col)

    logger.info("Training final %s on train+val (%d samples)...", alg_name, len(df_trainval))
    start = time.time()
    model = model_factory(best_params)
    model.fit(X_trainval, y_trainval)
    elapsed = time.time() - start

    # Final test set evaluation
    y_prob = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

    test_metrics = evaluate_classifier(
        y_test.values, y_prob, y_pred,
        label=f"Final_{alg_name}", n_classes=n_classes
    )
    test_metrics["training_time_seconds"] = round(elapsed, 2)
    test_metrics["dataset"] = "held-out test set (FINAL)"

    logger.info("FINAL TEST RESULTS: AUC-ROC=%.4f, F1=%.4f",
                test_metrics.get("auc_roc", 0), test_metrics.get("f1_macro", 0))

    return model, test_metrics, X_test, y_test


def save_model(model, algorithm_key: str, metrics: dict, feature_cols: List[str]) -> Path:
    """Save model checkpoint with metadata."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"diabetes_{algorithm_key}_phase1_{timestamp}.joblib"
    model_path = MODELS_DIR / filename

    payload = {
        "model": model,
        "feature_cols": feature_cols,
        "algorithm": algorithm_key,
        "disease": "diabetes",
        "phase": 1,
        "metrics": metrics,
        "trained_at": timestamp,
    }
    joblib.dump(payload, model_path)
    logger.info("Model saved to %s", model_path)
    return model_path


def log_experiment(run_data: dict):
    """Append a run to experiment_log.json (append-only)."""
    with open(EXPERIMENT_LOG, "r") as f:
        log = json.load(f)

    log["runs"].append(run_data)

    with open(EXPERIMENT_LOG, "w") as f:
        json.dump(log, f, indent=2)



# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train PrognosAI diabetes model")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2])
    parser.add_argument("--algorithm", type=str, default="all",
                        help="Algorithm key: all | lgbm | xgb | lr | rf | gb")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    logger.info("=== PrognosAI Diabetes Training — Phase %d ===", args.phase)

    # Load data
    df = load_diabetes_data(use_cache=not args.no_cache)
    df_train, df_val, df_test, feature_cols = prepare_for_training(df)

    # Select algorithms
    if args.algorithm == "all":
        alg_keys = list(ALGORITHM_MAP.keys())
    else:
        alg_keys = [args.algorithm]

    # Algorithm comparison
    logger.info("Running algorithm comparison: %s", alg_keys)
    comparison_results = run_algorithm_comparison(df_train, df_val, feature_cols, alg_keys)

    # Save comparison results
    comparison_df = make_comparison_table(comparison_results)
    comp_path = RESULTS_DIR / "algorithm_comparison.csv"
    comparison_df.to_csv(comp_path, index=False)
    logger.info("Comparison table saved: %s", comp_path)
    print("\n=== Algorithm Comparison (val set) ===")
    print(comparison_df.to_string(index=False))

    if not comparison_results:
        logger.error("No algorithms succeeded — check dependencies")
        return

    # Best model
    best = comparison_results[0]
    best_alg = best["algorithm_key"]
    best_params = best["hyperparameters"]

    logger.info("\nBest algorithm: %s (AUC=%.4f)", best["algorithm"], best.get("auc_roc"))

    # Train final model on train+val, evaluate on test
    model, test_metrics, X_test, y_test = train_final_model(
        df_train, df_val, df_test, feature_cols, best_alg, best_params
    )

    # Save model
    model_path = save_model(model, best_alg, test_metrics, feature_cols)

    # Log experiment
    run_id = f"diabetes_{best_alg}_phase1_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    log_experiment({
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "disease": "diabetes",
        "phase": args.phase,
        "algorithm": best["algorithm"],
        "dataset": "nidaankosh",
        "n_train": len(df_train) + len(df_val),
        "n_test": len(df_test),
        "hyperparameters": best_params,
        "features": feature_cols,
        "target": "diabetes_status (0=normal, 1=prediabetes, 2=diabetes)",
        "val_metrics": {k: best.get(k) for k in ["auc_roc", "auc_pr", "brier_score", "f1_macro"]},
        "test_metrics": {k: test_metrics.get(k) for k in ["auc_roc", "auc_pr", "brier_score", "f1_macro"]},
        "training_time_seconds": test_metrics.get("training_time_seconds"),
        "model_checkpoint": str(model_path.relative_to(Path(__file__).parent.parent.parent)),
        "notes": "Phase 1 knowledge distillation on NidaanKosh cross-sectional data",
    })

    print(f"\n=== FINAL TEST RESULTS ({best['algorithm']}) ===")
    print(f"AUC-ROC:    {test_metrics.get('auc_roc'):.4f}")
    print(f"AUC-PR:     {test_metrics.get('auc_pr'):.4f}")
    print(f"Brier:      {test_metrics.get('brier_score'):.4f}")
    print(f"F1 (macro): {test_metrics.get('f1_macro'):.4f}")
    print(f"Model:      {model_path}")


if __name__ == "__main__":
    main()
