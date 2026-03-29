"""
Liver fibrosis model training pipeline.

Mirrors diseases/diabetes/train.py structure.
Algorithm comparison loop runs independently — may select different winner than diabetes.

Usage:
  python diseases/liver_fibrosis/train.py --phase 1 --algorithm all
  python diseases/liver_fibrosis/train.py --phase 1 --algorithm lgbm
"""

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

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

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.evaluator import evaluate_classifier, make_comparison_table
from diseases.liver_fibrosis.data_prep import load_liver_data, prepare_for_training, get_X_y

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
# Model factories — liver fibrosis may need different defaults than diabetes
# ---------------------------------------------------------------------------

def get_lgbm(params: Optional[dict] = None):
    if not LGBM_AVAILABLE:
        raise ImportError("lightgbm not installed")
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
        raise ImportError("xgboost not installed")
    default = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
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
        {"C": 0.01}, {"C": 0.1}, {"C": 1.0}, {"C": 10.0},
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


def train_single_model(model, X_train, y_train, X_val, y_val, name, params, feature_cols, n_classes=3):
    start = time.time()
    nan_intolerant = ("LogisticRegression", "GradientBoosting")
    if any(t in name for t in nan_intolerant):
        X_train = X_train.fillna(X_train.median())
        X_val   = X_val.fillna(X_train.median())
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    y_prob = model.predict_proba(X_val)
    y_pred = model.predict(X_val)
    metrics = evaluate_classifier(y_val.values, y_prob, y_pred, label=name, n_classes=n_classes)
    metrics["training_time_seconds"] = round(elapsed, 2)
    metrics["hyperparameters"] = params
    return metrics, model


def run_algorithm_comparison(df_train, df_val, feature_cols, algorithms=None, n_classes=3, target_col="fib4_class"):
    if algorithms is None:
        algorithms = list(ALGORITHM_MAP.keys())

    X_train, y_train = get_X_y(df_train, feature_cols, target_col)
    X_val, y_val = get_X_y(df_val, feature_cols, target_col)
    all_results = []

    for alg_key in algorithms:
        if alg_key not in ALGORITHM_MAP:
            continue
        alg_name, model_factory = ALGORITHM_MAP[alg_key]
        if alg_key == "lgbm" and not LGBM_AVAILABLE:
            logger.warning("LightGBM not installed — skipping")
            continue
        if alg_key == "xgb" and not XGB_AVAILABLE:
            logger.warning("XGBoost not installed — skipping")
            continue

        logger.info("=== %s ===", alg_name)
        for i, params in enumerate(PARAM_GRIDS.get(alg_key, [{}])):
            try:
                model = model_factory(params)
                result, _ = train_single_model(
                    model, X_train, y_train, X_val, y_val,
                    f"{alg_name}_p{i}", params, feature_cols, n_classes
                )
                result["algorithm"] = alg_name
                result["algorithm_key"] = alg_key
                all_results.append(result)
                logger.info("  params%d: AUC=%.4f, F1=%.4f", i,
                            result.get("auc_roc", 0), result.get("f1_macro", 0))
            except Exception as e:
                logger.error("  %s params%d failed: %s", alg_name, i, e)

    all_results.sort(key=lambda x: x.get("auc_roc") or 0, reverse=True)
    return all_results


def train_final_model(df_train, df_val, df_test, feature_cols, best_algorithm, best_params, target_col="fib4_class", n_classes=3):
    alg_name, model_factory = ALGORITHM_MAP[best_algorithm]
    df_trainval = pd.concat([df_train, df_val], ignore_index=True)
    X_trainval, y_trainval = get_X_y(df_trainval, feature_cols, target_col)
    X_test, y_test = get_X_y(df_test, feature_cols, target_col)

    logger.info("Training final %s on train+val (%d samples)...", alg_name, len(df_trainval))
    start = time.time()
    model = model_factory(best_params)
    model.fit(X_trainval, y_trainval)
    elapsed = time.time() - start

    y_prob = model.predict_proba(X_test)
    y_pred = model.predict(X_test)
    test_metrics = evaluate_classifier(y_test.values, y_prob, y_pred,
                                       label=f"Final_{alg_name}", n_classes=n_classes)
    test_metrics["training_time_seconds"] = round(elapsed, 2)
    logger.info("FINAL TEST: AUC-ROC=%.4f, F1=%.4f",
                test_metrics.get("auc_roc", 0), test_metrics.get("f1_macro", 0))

    return model, test_metrics, X_test, y_test


def save_model(model, algorithm_key, metrics, feature_cols):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"liver_fibrosis_{algorithm_key}_phase1_{timestamp}.joblib"
    model_path = MODELS_DIR / filename
    payload = {
        "model": model, "feature_cols": feature_cols,
        "algorithm": algorithm_key, "disease": "liver_fibrosis",
        "phase": 1, "metrics": metrics,
        "trained_at": timestamp,
    }
    joblib.dump(payload, model_path)
    logger.info("Model saved to %s", model_path)
    return model_path


def log_experiment(run_data):
    with open(EXPERIMENT_LOG, "r") as f:
        log = json.load(f)
    log["runs"].append(run_data)
    with open(EXPERIMENT_LOG, "w") as f:
        json.dump(log, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2])
    parser.add_argument("--algorithm", type=str, default="all")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    logger.info("=== PrognosAI Liver Fibrosis Training — Phase %d ===", args.phase)

    df = load_liver_data(use_cache=not args.no_cache)
    df_train, df_val, df_test, feature_cols = prepare_for_training(df)

    alg_keys = list(ALGORITHM_MAP.keys()) if args.algorithm == "all" else [args.algorithm]

    comparison_results = run_algorithm_comparison(df_train, df_val, feature_cols, alg_keys)
    comparison_df = make_comparison_table(comparison_results)
    comp_path = RESULTS_DIR / "algorithm_comparison.csv"
    comparison_df.to_csv(comp_path, index=False)

    print("\n=== Algorithm Comparison (val set) ===")
    print(comparison_df.to_string(index=False))

    if not comparison_results:
        logger.error("No algorithms succeeded")
        return

    best = comparison_results[0]
    best_alg = best["algorithm_key"]
    best_params = best["hyperparameters"]
    logger.info("Best algorithm: %s (AUC=%.4f)", best["algorithm"], best.get("auc_roc"))

    model, test_metrics, X_test, y_test = train_final_model(
        df_train, df_val, df_test, feature_cols, best_alg, best_params
    )
    model_path = save_model(model, best_alg, test_metrics, feature_cols)

    run_id = f"liver_{best_alg}_phase1_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    log_experiment({
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "disease": "liver_fibrosis",
        "phase": 1,
        "algorithm": best["algorithm"],
        "dataset": "nidaankosh",
        "n_train": len(df_train) + len(df_val),
        "n_test": len(df_test),
        "hyperparameters": best_params,
        "features": feature_cols,
        "target": "fib4_class (0=low_risk, 1=indeterminate, 2=high_risk)",
        "val_metrics": {k: best.get(k) for k in ["auc_roc", "auc_pr", "brier_score", "f1_macro"]},
        "test_metrics": {k: test_metrics.get(k) for k in ["auc_roc", "auc_pr", "brier_score", "f1_macro"]},
        "training_time_seconds": test_metrics.get("training_time_seconds"),
        "model_checkpoint": str(model_path.relative_to(Path(__file__).parent.parent.parent)),
        "notes": "Phase 1 knowledge distillation on NidaanKosh. Target = FIB-4 classification.",
    })

    print(f"\n=== FINAL TEST RESULTS ({best['algorithm']}) ===")
    for k in ["auc_roc", "auc_pr", "brier_score", "f1_macro"]:
        v = test_metrics.get(k)
        print(f"{k:15s}: {v:.4f}" if v else f"{k:15s}: N/A")


if __name__ == "__main__":
    main()
