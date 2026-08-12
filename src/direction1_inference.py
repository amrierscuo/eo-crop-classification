"""Inference helpers for frozen Direction 1 TempCNN ensembles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from direction1_tempcnn import (
    FeatureFusionTempCNN,
    SingleTempCNN,
    transform_present_features,
)
from direction2_core import sha256_file


FEATURE_SENSOR_MAP = np.asarray([0] * 10 + [1] * 3 + [2] * 3, dtype=np.int8)


def validate_input_arrays(
    features: np.ndarray, presence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float32)
    available = np.asarray(presence, dtype=np.uint8)
    if values.ndim != 3 or values.shape[1:] != (16, 16):
        raise ValueError(f"features must have shape N x 16 x 16, got {values.shape}")
    if available.ndim != 3 or available.shape[1:] != (16, 3):
        raise ValueError(f"presence must have shape N x 16 x 3, got {available.shape}")
    if len(values) != len(available) or not len(values):
        raise ValueError("features and presence must contain the same non-zero sample count")
    if not np.isfinite(values).all():
        raise ValueError("features contain non-finite values")
    if not np.isin(available, [0, 1]).all():
        raise ValueError("presence must be binary")
    for channel, sensor in enumerate(FEATURE_SENSOR_MAP):
        missing = available[:, :, sensor] == 0
        if np.any(values[:, :, channel][missing] != 0):
            raise ValueError(
                f"feature channel {channel} is non-zero where sensor {sensor} is absent"
            )
    return values, available


def normalizer_from_checkpoint(
    payload: dict[str, Any], name: str
) -> tuple[np.ndarray, np.ndarray]:
    normalizer = payload["normalizers"][name]
    return (
        normalizer["mean"].detach().cpu().numpy().astype(np.float32, copy=False),
        normalizer["scale"].detach().cpu().numpy().astype(np.float32, copy=False),
    )


def prepare_external_branch(
    features: np.ndarray,
    presence: np.ndarray,
    branch: dict[str, Any],
    normalizer: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    channels = list(branch["feature_channels"])
    sensors = list(branch["presence_sensors"])
    selected = np.asarray(features[:, :, channels], dtype=np.float32)
    normalized = transform_present_features(
        selected,
        presence,
        list(branch["feature_sensor_map"]),
        normalizer[0],
        normalizer[1],
    )
    return np.concatenate([normalized, presence[:, :, sensors].astype(np.float32)], axis=2)


def prepare_external_view(
    features: np.ndarray,
    presence: np.ndarray,
    payload: dict[str, Any],
) -> list[np.ndarray]:
    view = payload["view_definition"]
    if view["model"] == "single_encoder":
        return [
            prepare_external_branch(
                features,
                presence,
                view,
                normalizer_from_checkpoint(payload, "single"),
            )
        ]
    return [
        prepare_external_branch(
            features,
            presence,
            view["branches"][branch_name],
            normalizer_from_checkpoint(payload, branch_name),
        )
        for branch_name in ("s2", "s1")
    ]


def model_from_checkpoint(payload: dict[str, Any]) -> torch.nn.Module:
    view = payload["view_definition"]
    architecture = payload["architecture"]
    if view["model"] == "single_encoder":
        channels = len(view["feature_channels"]) + len(view["presence_sensors"])
        model: torch.nn.Module = SingleTempCNN(channels, architecture)
    else:
        s2 = view["branches"]["s2"]
        s1 = view["branches"]["s1"]
        s2_channels = len(s2["feature_channels"]) + len(s2["presence_sensors"])
        s1_channels = len(s1["feature_channels"]) + len(s1["presence_sensors"])
        model = FeatureFusionTempCNN(s2_channels, s1_channels, architecture)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model


def probability_prediction(
    model: torch.nn.Module,
    arrays: list[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    dataset = TensorDataset(
        *[torch.from_numpy(np.asarray(array, dtype=np.float32)) for array in arrays]
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities: list[np.ndarray] = []
    model = model.to(device)
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            tensors = tuple(value.to(device) for value in batch)
            logits = model(*tensors)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities).astype(np.float32, copy=False)


@dataclass
class EnsembleResult:
    mean_probability: np.ndarray
    per_model_probability: np.ndarray
    predicted_class: np.ndarray
    confidence: np.ndarray
    entropy_nats: np.ndarray
    normalized_entropy: np.ndarray
    fold_vote_agreement: np.ndarray
    selected_class_probability_std: np.ndarray


def summarize_ensemble(per_model_probability: np.ndarray) -> EnsembleResult:
    probabilities = np.asarray(per_model_probability, dtype=np.float32)
    if probabilities.ndim != 3 or probabilities.shape[2] != 18:
        raise ValueError("per-model probabilities must have shape M x N x 18")
    mean = probabilities.mean(axis=0, dtype=np.float64).astype(np.float32)
    selected_zero = mean.argmax(axis=1)
    predicted = selected_zero.astype(np.int16) + 1
    confidence = mean[np.arange(len(mean)), selected_zero]
    safe = np.clip(mean.astype(np.float64), 1e-12, 1.0)
    entropy = -np.sum(safe * np.log(safe), axis=1)
    votes = probabilities.argmax(axis=2)
    agreement = np.mean(votes == selected_zero[None, :], axis=0)
    selected_probabilities = np.take_along_axis(
        probabilities, selected_zero[None, :, None], axis=2
    ).squeeze(2)
    return EnsembleResult(
        mean_probability=mean,
        per_model_probability=probabilities,
        predicted_class=predicted,
        confidence=confidence.astype(np.float32),
        entropy_nats=entropy.astype(np.float32),
        normalized_entropy=(entropy / np.log(18.0)).astype(np.float32),
        fold_vote_agreement=agreement.astype(np.float32),
        selected_class_probability_std=selected_probabilities.std(axis=0).astype(np.float32),
    )


def select_ensemble_models(
    index: pd.DataFrame,
    project_root: Path,
    split_regime: str,
    grid_condition: str,
    view: str,
    expected_models: int = 5,
) -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    selected = index.loc[
        index["split_regime"].eq(split_regime)
        & index["grid_condition"].eq(grid_condition)
        & index["view"].eq(view)
    ].sort_values("test_fold")
    if len(selected) != expected_models or selected["test_fold"].tolist() != list(
        range(1, expected_models + 1)
    ):
        raise RuntimeError("The requested ensemble does not contain exactly five ordered folds")
    models = []
    for row in selected.to_dict(orient="records"):
        path = project_root / row["model_path"]
        if not path.is_file() or sha256_file(path) != row["model_sha256"]:
            raise RuntimeError(f"Model checkpoint differs from registry: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload["split_regime"] != split_regime
            or payload["grid_condition"] != grid_condition
            or payload["task_key"] != row["task_key"]
        ):
            raise RuntimeError(f"Model checkpoint metadata differs from registry: {path}")
        models.append((path, payload, row))
    return models


def run_ensemble(
    models: list[tuple[Path, dict[str, Any], dict[str, Any]]],
    features: np.ndarray,
    presence: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> EnsembleResult:
    values, available = validate_input_arrays(features, presence)
    predictions = []
    for _, payload, _ in models:
        arrays = prepare_external_view(values, available, payload)
        model = model_from_checkpoint(payload)
        predictions.append(probability_prediction(model, arrays, batch_size, device))
    return summarize_ensemble(np.stack(predictions))
