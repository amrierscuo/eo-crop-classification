"""Helpers for the fixed-oracle Direction 1 Random Forest screen."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def view_matrix(
    features: np.ndarray,
    presence: np.ndarray,
    sample_indices: np.ndarray,
    geometry_index: int,
    grid_index: int,
    view: dict[str, Any],
) -> np.ndarray:
    """Flatten selected monthly channels plus explicit sensor presence."""
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    channels = np.asarray(view["feature_channels"], dtype=np.int64)
    sensors = np.asarray(view["presence_sensors"], dtype=np.int64)
    selected_features = np.asarray(
        features[sample_indices, geometry_index, grid_index][:, :, channels],
        dtype=np.float32,
    )
    selected_presence = np.asarray(
        presence[sample_indices][:, :, sensors], dtype=np.float32
    )
    return np.concatenate(
        [
            selected_features.reshape(len(sample_indices), -1),
            selected_presence.reshape(len(sample_indices), -1),
        ],
        axis=1,
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = np.arange(1, 19, dtype=int)
    per_class = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_f1": {str(label): float(per_class[label - 1]) for label in labels},
    }


def validate_oof_coverage(
    sample_indices: list[np.ndarray], sample_count: int
) -> dict[str, Any]:
    counts = np.zeros(sample_count, dtype=np.int16)
    for indices in sample_indices:
        counts[np.asarray(indices, dtype=np.int64)] += 1
    return {
        "samples": sample_count,
        "minimum_test_appearances": int(counts.min()),
        "maximum_test_appearances": int(counts.max()),
        "passed": bool(np.all(counts == 1)),
    }

