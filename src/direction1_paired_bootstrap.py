"""Efficient paired cluster bootstrap helpers for multiclass OOF predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


LABELS = np.arange(1, 19, dtype=np.int16)


def unit_class_counts(
    unit_codes: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit x class true, predicted and true-positive counts."""
    unit_codes = np.asarray(unit_codes, dtype=np.int64)
    y_true = np.asarray(y_true, dtype=np.int16)
    y_pred = np.asarray(y_pred, dtype=np.int16)
    if not (len(unit_codes) == len(y_true) == len(y_pred)):
        raise ValueError("Unit codes, truth and predictions must have equal length")
    true_counts = np.zeros((unit_count, len(LABELS)), dtype=np.float32)
    predicted_counts = np.zeros_like(true_counts)
    true_positive_counts = np.zeros_like(true_counts)
    np.add.at(true_counts, (unit_codes, y_true - 1), 1.0)
    np.add.at(predicted_counts, (unit_codes, y_pred - 1), 1.0)
    correct = y_true == y_pred
    np.add.at(true_positive_counts, (unit_codes[correct], y_true[correct] - 1), 1.0)
    return true_counts, predicted_counts, true_positive_counts


def macro_f1_from_counts(
    true_counts: np.ndarray,
    predicted_counts: np.ndarray,
    true_positive_counts: np.ndarray,
) -> np.ndarray:
    denominator = true_counts + predicted_counts
    f1 = np.divide(
        2.0 * true_positive_counts,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )
    return np.mean(f1, axis=-1)


def comparison_summary(
    bootstrap_delta: np.ndarray,
    point_delta: float,
) -> dict[str, Any]:
    values = np.asarray(bootstrap_delta, dtype=float)
    return {
        "point_delta": float(point_delta),
        "bootstrap_mean_delta": float(values.mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "bootstrap_probability_delta_gt_zero": float(np.mean(values > 0)),
        "ci_excludes_zero": bool(
            np.quantile(values, 0.025) > 0 or np.quantile(values, 0.975) < 0
        ),
    }


def factorize_units(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    codes, unique = pd.factorize(values.astype(str), sort=True)
    if np.any(codes < 0):
        raise ValueError("Bootstrap unit contains missing values")
    return codes.astype(np.int64), [str(value) for value in unique]

