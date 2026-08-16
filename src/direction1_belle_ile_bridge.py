"""Pure utilities for the direct Direction-2 to Belle-Ile bridge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch


def tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Return deterministic starts that cover an axis including its final pixel."""
    if length <= 0 or tile_size <= 0 or stride <= 0:
        raise ValueError("length, tile_size and stride must be positive")
    if stride > tile_size:
        raise ValueError("stride cannot exceed tile_size because that would leave gaps")
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def blend_weight(tile_size: int, edge_floor: float = 0.05) -> np.ndarray:
    """Return a positive raised-cosine weight for seam-resistant tile blending."""
    if tile_size <= 1:
        raise ValueError("tile_size must be greater than one")
    if not 0 < edge_floor <= 1:
        raise ValueError("edge_floor must be in (0, 1]")
    axis = np.hanning(tile_size).astype(np.float32)
    axis = edge_floor + (1.0 - edge_floor) * axis
    return np.outer(axis, axis).astype(np.float32)


def rgbnir_quality(
    image: np.ndarray,
    support: np.ndarray,
    policy: dict[str, Any],
) -> dict[str, float]:
    """Score one R,G,B,NIR observation without consulting crop labels."""
    image = np.asarray(image)
    support = np.asarray(support, dtype=bool)
    if image.ndim != 3 or image.shape[0] != 4:
        raise ValueError(f"Expected 4 x H x W R,G,B,NIR input, got {image.shape}")
    if image.shape[1:] != support.shape or not support.any():
        raise ValueError("support must be non-empty and align with the image")
    red, green, blue, nir = image.astype(np.float32, copy=False)
    selected = image[:, support]
    saturation = float(policy["invalid_nonpositive_or_saturated_threshold"])
    valid = np.isfinite(selected).all(axis=0)
    valid &= (selected > 0).all(axis=0)
    valid &= (selected < saturation).all(axis=0)
    visible = np.stack([red, green, blue])
    visible_mean = visible.mean(axis=0)
    relative_spread = (visible.max(axis=0) - visible.min(axis=0)) / np.maximum(visible_mean, 1.0)
    ndvi = (nir - red) / np.maximum(nir + red, 1.0)
    values = {
        "invalid_fraction": float(1.0 - valid.mean()),
        "white_fraction": float(
            ((visible_mean[support] > float(policy["white_visible_minimum"]))
             & (relative_spread[support] < float(policy["white_relative_spread_maximum"]))).mean()
        ),
        "bright_fraction": float(
            (visible_mean[support] > float(policy["bright_visible_minimum"])).mean()
        ),
        "dark_fraction": float(
            (visible_mean[support] < float(policy["dark_visible_maximum"])).mean()
        ),
        "low_ndvi_bright_fraction": float(
            ((visible_mean[support] > float(policy["low_ndvi_bright_visible_minimum"]))
             & (ndvi[support] < float(policy["low_ndvi_maximum"]))).mean()
        ),
    }
    values["quality_score"] = float(
        sum(values[name] * float(weight) for name, weight in policy["weights"].items())
    )
    return values


def select_temporal_pair(
    observations: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose the best observation in each chronological half from scored records."""
    ordered = sorted(observations, key=lambda row: (str(row["date"]), str(row["path"])))
    if len(ordered) < 2:
        raise ValueError("At least two observations are required")
    split = len(ordered) // 2
    early_anchor = 0.25 * (len(ordered) - 1)
    late_anchor = 0.75 * (len(ordered) - 1)

    def choose(indexes: range, anchor: float) -> dict[str, Any]:
        index = min(
            indexes,
            key=lambda value: (
                float(ordered[value]["quality_score"]),
                abs(value - anchor),
                str(ordered[value]["date"]),
                str(ordered[value]["path"]),
            ),
        )
        return ordered[index]

    return choose(range(0, split), early_anchor), choose(range(split, len(ordered)), late_anchor)


def infer_tiled_logits(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    output_channels: int,
    tile_size: int = 256,
    stride: int = 192,
    batch_size: int = 4,
    edge_floor: float = 0.05,
) -> np.ndarray:
    """Run a fully convolutional model over an image and blend overlapping logits."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("image must have C x H x W shape")
    if output_channels <= 0 or batch_size <= 0:
        raise ValueError("output_channels and batch_size must be positive")
    _, height, width = image.shape
    if height < tile_size or width < tile_size:
        pad_height = max(0, tile_size - height)
        pad_width = max(0, tile_size - width)
        image = np.pad(image, ((0, 0), (0, pad_height), (0, pad_width)), mode="reflect")
    padded_height, padded_width = image.shape[1:]
    rows = tile_starts(padded_height, tile_size, stride)
    columns = tile_starts(padded_width, tile_size, stride)
    coordinates = [(row, column) for row in rows for column in columns]
    weight = blend_weight(tile_size, edge_floor)
    accumulator = np.zeros((output_channels, padded_height, padded_width), dtype=np.float32)
    denominator = np.zeros((padded_height, padded_width), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(coordinates), batch_size):
            selected = coordinates[start : start + batch_size]
            batch = np.stack(
                [image[:, row : row + tile_size, column : column + tile_size] for row, column in selected]
            )
            logits = model(torch.from_numpy(batch).to(device)).float().cpu().numpy()
            if logits.shape != (len(selected), output_channels, tile_size, tile_size):
                raise RuntimeError(f"Unexpected tiled model output: {logits.shape}")
            for tile, (row, column) in zip(logits, selected, strict=True):
                accumulator[:, row : row + tile_size, column : column + tile_size] += tile * weight
                denominator[row : row + tile_size, column : column + tile_size] += weight
    if np.any(denominator <= 0):
        raise RuntimeError("Tile blending left uncovered pixels")
    blended = accumulator / denominator[None, :, :]
    return blended[:, :height, :width]


def direct_gate_decision(
    condition_rows: Sequence[dict[str, Any]],
    common_rows: Sequence[dict[str, Any]],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Apply the preregistered Belle-Ile support gate without changing thresholds."""
    condition_checks: dict[str, Any] = {}
    for row in condition_rows:
        checks = {
            "matched_parcels": int(row["matched_classification_parcels"])
            >= int(rule["minimum_matched_classification_parcels_per_condition"]),
            "match_rate": float(row["classification_match_rate"])
            >= float(rule["minimum_classification_match_rate_per_condition"]),
            "fold_coverage": int(row["minimum_matches_in_any_fold"])
            >= int(rule["minimum_matches_per_fold_per_condition"]),
        }
        condition_checks[str(row["condition"])] = {
            "values": dict(row),
            "checks": checks,
            "passed": all(checks.values()),
        }
    class_counts: dict[int, int] = {}
    fold_counts: dict[int, int] = {}
    for row in common_rows:
        crop_class = int(row["class_id"])
        fold = int(row["fold"])
        class_counts[crop_class] = class_counts.get(crop_class, 0) + 1
        fold_counts[fold] = fold_counts.get(fold, 0) + 1
    classes_with_ten = sum(value >= 10 for value in class_counts.values())
    common_checks = {
        "common_parcels": len(common_rows)
        >= int(rule["minimum_common_classification_parcels_all_conditions"]),
        "crop_class_coverage": classes_with_ten
        >= int(rule["minimum_crop_classes_with_at_least_ten_common_matches"]),
    }
    passed = all(item["passed"] for item in condition_checks.values()) and all(common_checks.values())
    return {
        "gate_version": 1,
        "status": "direct_belle_ile_classification_authorized" if passed else "direct_belle_ile_gate_failed",
        "passed": passed,
        "decision_rule": rule,
        "condition_checks": condition_checks,
        "common_support": {
            "classification_parcels": len(common_rows),
            "fold_counts": {str(key): value for key, value in sorted(fold_counts.items())},
            "crop_class_counts": {str(key): value for key, value in sorted(class_counts.items())},
            "crop_classes_with_at_least_ten_matches": classes_with_ten,
            "checks": common_checks,
        },
        "next_path": rule["authorized_next_path"] if passed else rule["failed_next_path"],
    }
