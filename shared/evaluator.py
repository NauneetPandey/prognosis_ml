"""
Model evaluation utilities for PrognosAI ML models.

Metrics: AUC-ROC, AUC-PR, Brier Score, F1 (macro), calibration error.
Also handles: calculator baseline comparison, per-class breakdowns.
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Dict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    f1_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve,
)

logger = logging.getLogger(__name__)


def evaluate_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    label: str = "model",
    n_classes: int = 2,
) -> dict:
    """
    Compute full evaluation suite for a classifier.

    Args:
        y_true: ground truth labels (0/1 for binary, 0/1/2 for 3-class)
        y_prob: predicted probabilities. Shape (n,) for binary or (n, k) for multiclass.
        y_pred: predicted class labels. If None, derived from y_prob with threshold.
        threshold: decision threshold for binary classification.
        label: name for this model in logs.
        n_classes: number of classes.

    Returns:
        dict of all metrics.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    metrics = {"label": label, "n_samples": len(y_true)}

    # AUC-ROC
    try:
        if n_classes == 2:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            metrics["auc_roc"] = round(float(roc_auc_score(y_true, prob_pos)), 4)
        else:
            metrics["auc_roc"] = round(float(roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"
            )), 4)
    except Exception as e:
        logger.warning("AUC-ROC failed: %s", e)
        metrics["auc_roc"] = None

    # AUC-PR (binary only or one-vs-rest for multiclass)
    try:
        if n_classes == 2:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            metrics["auc_pr"] = round(float(average_precision_score(y_true, prob_pos)), 4)
        else:
            # Macro-average one-vs-rest AUC-PR
            aupr_vals = []
            for cls in range(n_classes):
                binary_true = (y_true == cls).astype(int)
                prob_cls = y_prob[:, cls]
                aupr_vals.append(average_precision_score(binary_true, prob_cls))
            metrics["auc_pr"] = round(float(np.mean(aupr_vals)), 4)
    except Exception as e:
        logger.warning("AUC-PR failed: %s", e)
        metrics["auc_pr"] = None

    # Brier Score (binary)
    try:
        if n_classes == 2:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            metrics["brier_score"] = round(float(brier_score_loss(y_true, prob_pos)), 4)
        else:
            # Average Brier score over classes
            brier_vals = []
            for cls in range(n_classes):
                binary_true = (y_true == cls).astype(int)
                prob_cls = y_prob[:, cls]
                brier_vals.append(brier_score_loss(binary_true, prob_cls))
            metrics["brier_score"] = round(float(np.mean(brier_vals)), 4)
    except Exception as e:
        logger.warning("Brier score failed: %s", e)
        metrics["brier_score"] = None

    # F1 macro
    if y_pred is None:
        if n_classes == 2:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            y_pred = (prob_pos >= threshold).astype(int)
        else:
            y_pred = np.argmax(y_prob, axis=1)
    try:
        metrics["f1_macro"] = round(float(f1_score(y_true, y_pred, average="macro")), 4)
    except Exception as e:
        logger.warning("F1 failed: %s", e)
        metrics["f1_macro"] = None

    # Classification report
    try:
        metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True)
    except Exception:
        pass

    # Class distribution
    unique, counts = np.unique(y_true, return_counts=True)
    metrics["class_distribution"] = {int(k): int(v) for k, v in zip(unique, counts)}

    logger.info("[%s] AUC-ROC=%.4f | AUC-PR=%.4f | Brier=%.4f | F1=%.4f",
                label,
                metrics.get("auc_roc", 0),
                metrics.get("auc_pr", 0),
                metrics.get("brier_score", 0),
                metrics.get("f1_macro", 0))

    return metrics


def compute_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Compute Expected Calibration Error (ECE) for binary classifier.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        avg_pred = float(y_prob[mask].mean())
        avg_true = float(y_true[mask].mean())
        n = int(mask.sum())
        ece += (n / len(y_true)) * abs(avg_pred - avg_true)
        bin_stats.append({"bin_center": round((bins[i] + bins[i+1]) / 2, 2),
                          "avg_predicted": round(avg_pred, 4),
                          "avg_actual": round(avg_true, 4),
                          "n": n})

    return {"ece": round(ece, 4), "bins": bin_stats}


def compare_model_vs_calculator(
    y_true: np.ndarray,
    model_pred: np.ndarray,
    calculator_pred: np.ndarray,
    label_model: str = "ML Model",
    label_calc: str = "Calculator",
) -> dict:
    """
    Compare ML model vs clinical calculator on same test set.
    Returns agreement rate and disagreement analysis.
    """
    y_true = np.asarray(y_true)
    model_pred = np.asarray(model_pred)
    calculator_pred = np.asarray(calculator_pred)

    agreement_rate = float(np.mean(model_pred == calculator_pred))

    # Cases where model says higher risk than calculator
    model_higher = np.sum((model_pred > calculator_pred))
    calculator_higher = np.sum((calculator_pred > model_pred))

    # Calculate AUC for both (if y_true has real outcomes, which in Phase 1 it doesn't)
    result = {
        "agreement_rate": round(agreement_rate, 4),
        "model_higher_than_calculator": int(model_higher),
        "calculator_higher_than_model": int(calculator_higher),
        "n_samples": len(y_true),
    }

    try:
        result["model_auc"] = round(float(roc_auc_score(
            (y_true > 0).astype(int),
            (model_pred > 0).astype(int)
        )), 4)
        result["calculator_auc"] = round(float(roc_auc_score(
            (y_true > 0).astype(int),
            (calculator_pred > 0).astype(int)
        )), 4)
    except Exception:
        pass  # Not meaningful in Phase 1 where y_true IS the calculator output

    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc_curves(
    results: List[dict],
    y_true: np.ndarray,
    y_probs: Dict[str, np.ndarray],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot ROC curves for multiple models on the same axes."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC=0.50)")

    for name, prob in y_probs.items():
        if prob.ndim == 2:
            prob = prob[:, 1]
        fpr, tpr, _ = roc_curve(y_true > 0, prob)
        auc = roc_auc_score(y_true > 0, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Algorithm Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("ROC curves saved to %s", save_path)

    return fig


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str = "model",
    n_bins: int = 10,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot reliability/calibration curve."""
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

    prob_true, prob_pred = calibration_curve(y_true > 0, y_prob, n_bins=n_bins, strategy="quantile")
    ax.plot(prob_pred, prob_true, "s-", label=label)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Curve — {label}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Calibration curve saved to %s", save_path)

    return fig


def make_comparison_table(metrics_list: List[dict]) -> pd.DataFrame:
    """Format a list of evaluate_classifier() results into a comparison DataFrame."""
    rows = []
    for m in metrics_list:
        rows.append({
            "Algorithm": m.get("label", "?"),
            "AUC-ROC": m.get("auc_roc"),
            "AUC-PR": m.get("auc_pr"),
            "Brier Score": m.get("brier_score"),
            "F1 (macro)": m.get("f1_macro"),
            "N": m.get("n_samples"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("AUC-ROC", ascending=False).reset_index(drop=True)
    return df
