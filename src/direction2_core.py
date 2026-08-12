"""Core data, model, metric, and fusion utilities for research direction 2."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage import measure, morphology
from torch import nn
from torch.utils.data import Dataset


IGNORE_LABEL = 3
BOUNDARY_CLASS = 2


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


class FTWRwandaDataset(Dataset):
    """Small deterministic loader for the standardized FTW Rwanda release.

    Channel order follows the official FTW loader: window B first, window A
    second.  Each four-channel window is RGB+NIR and reflectance is divided by
    3000, matching the released FTW baseline.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        temporal_mode: str = "stacked",
        augment: bool = False,
        seed: int = 20260811,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if temporal_mode not in {"stacked", "window_a", "window_b"}:
            raise ValueError(f"Unknown temporal mode: {temporal_mode}")
        self.root = Path(root)
        chips = gpd.read_parquet(self.root / "chips_rwanda.parquet")
        self.records = (
            chips.loc[chips["split"] == split, ["aoi_id", "split"]]
            .sort_values("aoi_id")
            .reset_index(drop=True)
        )
        self.split = split
        self.temporal_mode = temporal_mode
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0

    @property
    def in_channels(self) -> int:
        return 8 if self.temporal_mode == "stacked" else 4

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _paths(self, aoi_id: str) -> dict[str, Path]:
        return {
            "window_a": self.root / "s2_images" / "window_a" / f"{aoi_id}.tif",
            "window_b": self.root / "s2_images" / "window_b" / f"{aoi_id}.tif",
            "semantic": self.root / "label_masks" / "semantic_3class" / f"{aoi_id}.tif",
            "instance": self.root / "label_masks" / "instance" / f"{aoi_id}.tif",
        }

    def _augment(
        self, image: np.ndarray, semantic: np.ndarray, instance: np.ndarray, index: int, aoi_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        stable_aoi = int(hashlib.sha256(aoi_id.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch + 9_973 * index + stable_aoi)
        rotations = int(rng.integers(0, 4))
        if rotations:
            image = np.rot90(image, rotations, axes=(1, 2))
            semantic = np.rot90(semantic, rotations, axes=(0, 1))
            instance = np.rot90(instance, rotations, axes=(0, 1))
        if rng.random() < 0.5:
            image = np.flip(image, axis=2)
            semantic = np.flip(semantic, axis=1)
            instance = np.flip(instance, axis=1)
        if rng.random() < 0.5:
            image = np.flip(image, axis=1)
            semantic = np.flip(semantic, axis=0)
            instance = np.flip(instance, axis=0)
        return image, semantic, instance

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.records.iloc[index]
        aoi_id = str(row["aoi_id"])
        paths = self._paths(aoi_id)
        with rasterio.open(paths["window_b"]) as dataset:
            window_b = dataset.read()
        with rasterio.open(paths["window_a"]) as dataset:
            window_a = dataset.read()
        with rasterio.open(paths["semantic"]) as dataset:
            semantic = dataset.read(1)
        with rasterio.open(paths["instance"]) as dataset:
            instance = dataset.read(1)
        if self.temporal_mode == "stacked":
            image = np.concatenate([window_b, window_a], axis=0)
        elif self.temporal_mode == "window_a":
            image = window_a
        else:
            image = window_b
        image = image.astype(np.float32) / 3000.0
        if self.augment:
            image, semantic, instance = self._augment(image, semantic, instance, index, aoi_id)
        image = np.ascontiguousarray(image)
        semantic = np.ascontiguousarray(semantic.astype(np.int64))
        instance = np.ascontiguousarray(instance.astype(np.int64))
        boundary_target = np.full(semantic.shape, -1, dtype=np.int64)
        valid = semantic != IGNORE_LABEL
        boundary_target[valid] = (semantic[valid] == BOUNDARY_CLASS).astype(np.int64)
        return {
            "image": torch.from_numpy(image),
            "semantic": torch.from_numpy(semantic),
            "boundary_target": torch.from_numpy(boundary_target),
            "instance": torch.from_numpy(instance),
            "aoi_id": aoi_id,
            "split": self.split,
        }


def make_boundary_model(in_channels: int, encoder: str = "resnet18") -> nn.Module:
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
        activation=None,
    )


def load_ftw_teacher(checkpoint: str | Path, device: torch.device) -> nn.Module:
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hyper = payload.get("hyper_parameters", {})
    expected = {
        "model": "unet",
        "backbone": "efficientnet-b3",
        "in_channels": 8,
        "num_classes": 3,
    }
    mismatches = {key: (hyper.get(key), value) for key, value in expected.items() if hyper.get(key) != value}
    if mismatches:
        raise RuntimeError(f"Unexpected FTW checkpoint metadata: {mismatches}")
    model = smp.Unet(
        encoder_name="efficientnet-b3",
        encoder_weights=None,
        in_channels=8,
        classes=3,
        activation=None,
    )
    state = {
        key.removeprefix("model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def masked_boundary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: float,
    dice_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = logits[:, 0]
    valid = target >= 0
    if not torch.any(valid):
        raise RuntimeError("Batch has no labelled pixels")
    true = target[valid].float()
    selected_logits = logits[valid]
    bce = F.binary_cross_entropy_with_logits(
        selected_logits,
        true,
        pos_weight=torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype),
    )
    probabilities = torch.sigmoid(selected_logits)
    intersection = (probabilities * true).sum()
    dice = (2 * intersection + 1.0) / (probabilities.sum() + true.sum() + 1.0)
    dice_loss = 1.0 - dice
    total = bce + dice_weight * dice_loss
    return total, {"bce": float(bce.detach()), "dice_loss": float(dice_loss.detach())}


def estimate_pos_weight(dataset: FTWRwandaDataset) -> float:
    positives = 0
    negatives = 0
    for index in range(len(dataset)):
        target = dataset[index]["boundary_target"].numpy()
        positives += int((target == 1).sum())
        negatives += int((target == 0).sum())
    if positives == 0:
        raise RuntimeError("No positive boundary pixels")
    return negatives / positives


def boundary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    tolerance_pixels: int = 0,
) -> dict[str, float | int]:
    truth = np.asarray(truth, dtype=bool) & valid
    prediction = np.asarray(prediction, dtype=bool) & valid
    if tolerance_pixels > 0:
        structure = ndimage.generate_binary_structure(2, 2)
        dilated_truth = ndimage.binary_dilation(truth, structure=structure, iterations=tolerance_pixels) & valid
        dilated_prediction = ndimage.binary_dilation(prediction, structure=structure, iterations=tolerance_pixels) & valid
        true_positive_precision = int((prediction & dilated_truth).sum())
        true_positive_recall = int((truth & dilated_prediction).sum())
    else:
        matched = int((truth & prediction).sum())
        true_positive_precision = matched
        true_positive_recall = matched
    predicted = int(prediction.sum())
    actual = int(truth.sum())
    precision = true_positive_precision / predicted if predicted else (1.0 if actual == 0 else 0.0)
    recall = true_positive_recall / actual if actual else (1.0 if predicted == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if tolerance_pixels == 0:
        intersection = int((truth & prediction).sum())
        union = int((truth | prediction).sum())
        iou = intersection / union if union else 1.0
    else:
        iou = float("nan")
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "predicted_pixels": predicted,
        "true_pixels": actual,
    }


def tile_boundary_metrics(
    semantic: np.ndarray,
    boundary_probability: np.ndarray,
    threshold: float,
    tolerances: Sequence[int] = (0, 1, 2),
) -> dict[str, float | int]:
    valid = semantic != IGNORE_LABEL
    truth = semantic == BOUNDARY_CLASS
    prediction = boundary_probability >= threshold
    output: dict[str, float | int] = {
        "threshold": float(threshold),
        "valid_pixels": int(valid.sum()),
    }
    for tolerance in tolerances:
        metrics = boundary_metrics(truth, prediction, valid, tolerance)
        output.update({f"boundary_{key}_tol{tolerance}": value for key, value in metrics.items()})
    return output


def bootstrap_mean_ci(
    values: Iterable[float], repetitions: int, seed: int, confidence: float = 0.95
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n_tiles": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(repetitions, array.size), replace=True).mean(axis=1)
    alpha = 1.0 - confidence
    return {
        "n_tiles": int(array.size),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
    }


def fuse_teacher_and_boundary(
    teacher_probabilities: np.ndarray,
    boundary_probability: np.ndarray,
    decision_threshold: float = 0.5,
) -> np.ndarray:
    if teacher_probabilities.shape[0] != 3:
        raise ValueError("Teacher probabilities must have three classes")
    if not 0 < decision_threshold < 1:
        raise ValueError("decision_threshold must be strictly between zero and one")
    background = np.clip(teacher_probabilities[0], 0.0, 1.0)
    raw_boundary = np.clip(boundary_probability, 1e-6, 1 - 1e-6)
    raw_logit = np.log(raw_boundary / (1.0 - raw_boundary))
    threshold_logit = math.log(decision_threshold / (1.0 - decision_threshold))
    calibrated_boundary = 1.0 / (1.0 + np.exp(-(raw_logit - threshold_logit)))
    boundary = (1.0 - background) * calibrated_boundary
    interior = (1.0 - background) * (1.0 - calibrated_boundary)
    fused = np.stack([background, interior, boundary], axis=0)
    denominator = np.maximum(fused.sum(axis=0, keepdims=True), 1e-8)
    return fused / denominator


def semantic_to_instances(semantic: np.ndarray, minimum_area_pixels: int = 4) -> np.ndarray:
    interior = semantic == 1
    interior = morphology.remove_small_objects(interior, min_size=minimum_area_pixels)
    return measure.label(interior, connectivity=1).astype(np.int32)


def object_core_metrics(
    ground_truth_instance: np.ndarray,
    ground_truth_semantic: np.ndarray,
    predicted_semantic: np.ndarray,
    minimum_area_pixels: int = 4,
    match_iou: float = 0.5,
) -> dict[str, float | int]:
    valid = ground_truth_semantic != IGNORE_LABEL
    ground_truth = ground_truth_instance.copy()
    ground_truth[(ground_truth_semantic != 1) | ~valid] = 0
    predicted = semantic_to_instances(predicted_semantic, minimum_area_pixels)
    predicted[~valid] = 0
    ground_ids = np.unique(ground_truth)
    ground_ids = ground_ids[ground_ids > 0]
    predicted_ids = np.unique(predicted)
    predicted_ids = predicted_ids[predicted_ids > 0]
    if len(ground_ids) == 0 or len(predicted_ids) == 0:
        matched = 0
        precision = 1.0 if len(predicted_ids) == 0 and len(ground_ids) == 0 else 0.0
        recall = precision
        return {
            "true_objects": int(len(ground_ids)),
            "predicted_objects": int(len(predicted_ids)),
            "matched_objects": matched,
            "object_precision": precision,
            "object_recall": recall,
            "object_f1": precision,
            "mean_matched_iou": float("nan"),
            "count_error": int(len(predicted_ids) - len(ground_ids)),
        }
    iou_matrix = np.zeros((len(ground_ids), len(predicted_ids)), dtype=float)
    ground_areas = {identifier: int((ground_truth == identifier).sum()) for identifier in ground_ids}
    predicted_areas = {identifier: int((predicted == identifier).sum()) for identifier in predicted_ids}
    for ground_index, ground_id in enumerate(ground_ids):
        ground_mask = ground_truth == ground_id
        overlapping = np.unique(predicted[ground_mask])
        for predicted_id in overlapping[overlapping > 0]:
            predicted_index = int(np.searchsorted(predicted_ids, predicted_id))
            intersection = int((ground_mask & (predicted == predicted_id)).sum())
            union = ground_areas[ground_id] + predicted_areas[predicted_id] - intersection
            iou_matrix[ground_index, predicted_index] = intersection / union if union else 0.0
    ground_match, predicted_match = linear_sum_assignment(-iou_matrix)
    matched_ious = iou_matrix[ground_match, predicted_match]
    accepted = matched_ious >= match_iou
    matched = int(accepted.sum())
    precision = matched / len(predicted_ids)
    recall = matched / len(ground_ids)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_objects": int(len(ground_ids)),
        "predicted_objects": int(len(predicted_ids)),
        "matched_objects": matched,
        "object_precision": float(precision),
        "object_recall": float(recall),
        "object_f1": float(f1),
        "mean_matched_iou": float(matched_ious[accepted].mean()) if matched else float("nan"),
        "count_error": int(len(predicted_ids) - len(ground_ids)),
    }


@dataclass(frozen=True)
class RuntimeRecord:
    seed: int
    device: str
    torch_version: str
    cuda_runtime: str | None
    gpu_name: str | None


def runtime_record(seed: int, device: torch.device) -> RuntimeRecord:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return RuntimeRecord(
        seed=seed,
        device=str(device),
        torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda,
        gpu_name=gpu_name,
    )


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
