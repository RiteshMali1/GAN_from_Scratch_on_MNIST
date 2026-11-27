"""Numerical evaluation helpers that report measured, classifier-based results."""

from __future__ import annotations

import numpy as np


def classification_metrics(
    targets: list[int] | np.ndarray,
    predictions: list[int] | np.ndarray,
    num_classes: int = 10,
) -> dict:
    target_array = np.asarray(targets, dtype=np.int64)
    prediction_array = np.asarray(predictions, dtype=np.int64)
    if target_array.shape != prediction_array.shape or target_array.size == 0:
        raise ValueError("Targets and predictions must be non-empty arrays of equal shape.")
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (target_array, prediction_array), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    precision = true_positive / np.maximum(confusion.sum(axis=0), 1)
    recall = true_positive / np.maximum(confusion.sum(axis=1), 1)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": float(true_positive.sum() / target_array.size),
        "confusion_matrix": confusion.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "sample_count": int(target_array.size),
    }


def feature_frechet_distance(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]:
        raise ValueError("Feature arrays must be two-dimensional and have matching feature widths.")
    if min(len(real), len(generated)) < 2:
        raise ValueError("At least two real and generated samples are required.")

    mean_real = real.mean(axis=0)
    mean_generated = generated.mean(axis=0)
    covariance_real = np.cov(real, rowvar=False)
    covariance_generated = np.cov(generated, rowvar=False)
    values, vectors = np.linalg.eigh(covariance_real)
    sqrt_real = (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T
    middle = sqrt_real @ covariance_generated @ sqrt_real
    middle_values = np.linalg.eigvalsh((middle + middle.T) / 2)
    trace_sqrt = np.sqrt(np.clip(middle_values, 0, None)).sum()
    distance = (
        np.square(mean_real - mean_generated).sum()
        + np.trace(covariance_real)
        + np.trace(covariance_generated)
        - 2 * trace_sqrt
    )
    return float(max(distance, 0.0))
