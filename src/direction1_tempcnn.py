"""TempCNN models and leakage-safe preprocessing for Direction 1."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fit_present_normalizer(
    features: np.ndarray,
    presence: np.ndarray,
    feature_sensor_map: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel statistics using present training months only."""
    values = np.asarray(features, dtype=np.float32)
    present = np.asarray(presence, dtype=np.uint8)
    if values.ndim != 3 or present.ndim != 3:
        raise ValueError("Features and presence must be N x T x C tensors")
    if values.shape[:2] != present.shape[:2] or values.shape[2] != len(feature_sensor_map):
        raise ValueError("Feature/presence shapes differ from the sensor map")
    means = np.zeros(values.shape[2], dtype=np.float32)
    scales = np.ones(values.shape[2], dtype=np.float32)
    for channel, sensor in enumerate(feature_sensor_map):
        selected = present[:, :, sensor].astype(bool)
        observed = values[:, :, channel][selected]
        if not len(observed):
            raise ValueError(f"No present training values for feature channel {channel}")
        means[channel] = float(observed.mean(dtype=np.float64))
        scale = float(observed.std(dtype=np.float64))
        scales[channel] = scale if scale > 1e-6 else 1.0
    return means, scales


def transform_present_features(
    features: np.ndarray,
    presence: np.ndarray,
    feature_sensor_map: list[int],
    means: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    present = np.asarray(presence, dtype=np.uint8)
    result = np.zeros_like(values, dtype=np.float32)
    for channel, sensor in enumerate(feature_sensor_map):
        selected = present[:, :, sensor].astype(bool)
        result[:, :, channel][selected] = (
            values[:, :, channel][selected] - float(means[channel])
        ) / float(scales[channel])
    return result


def prepare_branch(
    features: np.ndarray,
    presence: np.ndarray,
    sample_indices: np.ndarray,
    geometry_index: int,
    grid_index: int,
    branch: dict[str, Any],
    normalizer: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    indices = np.asarray(sample_indices, dtype=np.int64)
    channels = list(branch["feature_channels"])
    sensors = list(branch["presence_sensors"])
    selected_features = np.asarray(
        features[indices, geometry_index, grid_index][:, :, channels], dtype=np.float32
    )
    selected_presence = np.asarray(presence[indices], dtype=np.uint8)
    if normalizer is None:
        normalizer = fit_present_normalizer(
            selected_features, selected_presence, list(branch["feature_sensor_map"])
        )
    normalized = transform_present_features(
        selected_features,
        selected_presence,
        list(branch["feature_sensor_map"]),
        normalizer[0],
        normalizer[1],
    )
    appended_presence = selected_presence[:, :, sensors].astype(np.float32)
    return np.concatenate([normalized, appended_presence], axis=2), normalizer


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        embedding_channels: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, embedding_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(embedding_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values.transpose(1, 2)).squeeze(-1)


class SingleTempCNN(nn.Module):
    def __init__(self, input_channels: int, architecture: dict[str, Any]) -> None:
        super().__init__()
        self.encoder = TemporalEncoder(
            input_channels,
            int(architecture["hidden_channels"]),
            int(architecture["embedding_channels"]),
            int(architecture["kernel_size"]),
            float(architecture["dropout"]),
        )
        self.classifier = nn.Linear(
            int(architecture["embedding_channels"]), int(architecture["classes"])
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(values))


class FeatureFusionTempCNN(nn.Module):
    def __init__(self, s2_channels: int, s1_channels: int, architecture: dict[str, Any]) -> None:
        super().__init__()
        embedding = int(architecture["embedding_channels"])
        arguments = (
            int(architecture["hidden_channels"]),
            embedding,
            int(architecture["kernel_size"]),
            float(architecture["dropout"]),
        )
        self.s2_encoder = TemporalEncoder(s2_channels, *arguments)
        self.s1_encoder = TemporalEncoder(s1_channels, *arguments)
        self.classifier = nn.Sequential(
            nn.Linear(2 * embedding, embedding),
            nn.ReLU(),
            nn.Dropout(float(architecture["dropout"])),
            nn.Linear(embedding, int(architecture["classes"])),
        )

    def forward(self, s2: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        return self.classifier(
            torch.cat([self.s2_encoder(s2), self.s1_encoder(s1)], dim=1)
        )


def inverse_frequency_weights(labels: np.ndarray, classes: int = 18) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=classes + 1)[1:]
    if np.any(counts == 0):
        raise ValueError("Every class is required in the training subset")
    weights = counts.sum() / (classes * counts.astype(np.float64))
    return weights.astype(np.float32)


@dataclass
class TrainingResult:
    model: nn.Module
    best_epoch: int
    best_validation_macro_f1: float
    history: list[dict[str, float | int]]


def _forward(model: nn.Module, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return model(*batch[:-1])


def predict_model(
    model: nn.Module,
    arrays: list[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    dataset = TensorDataset(
        *[torch.from_numpy(np.asarray(array, dtype=np.float32)) for array in arrays],
        torch.zeros(len(arrays[0]), dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            tensors = tuple(value.to(device) for value in batch)
            predictions.append((_forward(model, tensors).argmax(dim=1) + 1).cpu().numpy())
    return np.concatenate(predictions).astype(np.int16)


def train_model(
    model: nn.Module,
    train_arrays: list[np.ndarray],
    train_labels: np.ndarray,
    validation_arrays: list[np.ndarray],
    validation_labels: np.ndarray,
    optimization: dict[str, Any],
    device: torch.device,
    seed: int,
) -> TrainingResult:
    seed_everything(seed)
    model = model.to(device)
    labels_zero = np.asarray(train_labels, dtype=np.int64) - 1
    dataset = TensorDataset(
        *[torch.from_numpy(np.asarray(array, dtype=np.float32)) for array in train_arrays],
        torch.from_numpy(labels_zero),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(optimization["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.from_numpy(inverse_frequency_weights(train_labels)).to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(optimization["mixed_precision"] and device.type == "cuda")
    )
    best_score = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    stale = 0
    for epoch in range(1, int(optimization["epochs_maximum"]) + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in loader:
            tensors = tuple(value.to(device, non_blocking=True) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=bool(optimization["mixed_precision"] and device.type == "cuda")
            ):
                logits = _forward(model, tensors)
                loss = loss_fn(logits, tensors[-1])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(optimization["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(tensors[-1])
            total_samples += len(tensors[-1])
        validation_prediction = predict_model(
            model,
            validation_arrays,
            int(optimization["batch_size"]),
            device,
        )
        validation_score = float(
            f1_score(
                validation_labels,
                validation_prediction,
                labels=np.arange(1, 19),
                average="macro",
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / total_samples,
                "validation_macro_f1": validation_score,
            }
        )
        if validation_score > best_score + 1e-8:
            best_score = validation_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(optimization["early_stopping_patience"]):
            break
    if best_state is None:
        raise RuntimeError("Training produced no valid model state")
    model.load_state_dict(best_state)
    return TrainingResult(model, best_epoch, float(best_score), history)

