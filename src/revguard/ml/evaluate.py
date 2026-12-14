"""Rigorous model evaluation: CIs via bootstrapping, calibration, slices, and latency."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on validation probabilities."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.15, 0.80, 27):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstraps: int = 400,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 95% confidence intervals via stratified bootstrap resampling."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    roc_scores: list[float] = []
    pr_scores: list[float] = []
    f1_scores: list[float] = []
    brier_scores: list[float] = []

    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        roc_scores.append(roc_auc_score(yt, yp))
        pr_scores.append(average_precision_score(yt, yp))
        f1_scores.append(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))
        brier_scores.append(brier_score_loss(yt, yp))

    def summarize(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "ci_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {
        "roc_auc": summarize(roc_scores),
        "pr_auc": summarize(pr_scores),
        "f1": summarize(f1_scores),
        "brier": summarize(brier_scores),
    }


def compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 6
) -> list[dict[str, Any]]:
    """Compute quantile calibration bins comparing predicted vs empirical churn rates."""
    df_tmp = pd.DataFrame({"y": y_true, "p": y_prob})
    df_tmp["bin"] = pd.qcut(df_tmp["p"], q=n_bins, labels=False, duplicates="drop")
    bins: list[dict[str, Any]] = []
    for bin_id, grp in df_tmp.groupby("bin", sort=True):
        bins.append(
            {
                "bin": int(bin_id),
                "count": int(len(grp)),
                "mean_predicted_prob": round(float(grp["p"].mean()), 4),
                "observed_churn_rate": round(float(grp["y"].mean()), 4),
            }
        )
    return bins


def compute_slice_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    slice_col: str = "segment",
) -> list[dict[str, Any]]:
    """Evaluate model performance across subpopulations to detect slice disparities."""
    slices: list[dict[str, Any]] = []
    for val, idx in test_df.groupby(slice_col).groups.items():
        pos = np.array(list(idx))
        yt = y_true[pos]
        yp = y_prob[pos]
        preds = (yp >= threshold).astype(int)
        slices.append(
            {
                "slice_value": str(val),
                "count": int(len(pos)),
                "positive_rate": round(float(yt.mean()), 4),
                "roc_auc": round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) > 1 else None,
                "pr_auc": round(float(average_precision_score(yt, yp)), 4) if len(np.unique(yt)) > 1 else None,
                "f1": round(float(f1_score(yt, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, preds, zero_division=0)), 4),
                "precision": round(float(precision_score(yt, preds, zero_division=0)), 4),
            }
        )
    return sorted(slices, key=lambda s: s["count"], reverse=True)


def evaluate_classifier_model(
    name: str,
    test_df: pd.DataFrame,
    y_true_churn: np.ndarray,
    predict_fn: Callable[[], np.ndarray],
    threshold: float,
    y_true_nrr: np.ndarray | None = None,
    y_pred_nrr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run standardized evaluation including latency, point metrics, CIs, CM, and slices."""
    t0 = time.perf_counter()
    y_prob = np.clip(np.asarray(predict_fn(), dtype=float), 1e-6, 1.0 - 1e-6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_churn, y_pred, labels=[0, 1]).ravel()
    cis = bootstrap_ci(y_true_churn, y_prob, threshold=threshold)

    result: dict[str, Any] = {
        "model_name": name,
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y_true_churn, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true_churn, y_prob)), 4),
        "f1": round(float(f1_score(y_true_churn, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true_churn, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_churn, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true_churn, y_prob)), 4),
        "bootstrap_95_ci": cis,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "batch_inference_ms": round(elapsed_ms, 2),
        "calibration_bins": compute_calibration_bins(y_true_churn, y_prob),
        "segment_slices": compute_slice_metrics(test_df, y_true_churn, y_prob, threshold, "segment"),
    }

    if y_true_nrr is not None and y_pred_nrr is not None:
        result["nrr_mae_pct"] = round(float(mean_absolute_error(y_true_nrr, y_pred_nrr)), 3)
        result["nrr_rmse_pct"] = round(float(root_mean_squared_error(y_true_nrr, y_pred_nrr)), 3)

    return result
