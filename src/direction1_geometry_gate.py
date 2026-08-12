"""Pure preprocessing, reference-geometry, and matching logic for Direction 1."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries


PASTIS_S2_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
MODEL_BANDS = ("B04", "B03", "B02", "B08")
MODEL_BAND_INDICES = tuple(PASTIS_S2_BANDS.index(band) for band in MODEL_BANDS)

DEFAULT_QUALITY_POLICY = {
    "invalid_nonpositive_or_saturated_threshold": 10_000.0,
    "white_visible_minimum": 2500.0,
    "white_relative_spread_maximum": 0.18,
    "bright_visible_minimum": 4500.0,
    "dark_visible_maximum": 200.0,
    "low_ndvi_bright_visible_minimum": 2000.0,
    "low_ndvi_maximum": 0.05,
    "weights": {
        "invalid_fraction": 1.0,
        "white_fraction": 1.0,
        "bright_fraction": 0.25,
        "dark_fraction": 0.25,
        "low_ndvi_bright_fraction": 0.25,
    },
}


def invalid_pixel_fraction(
    image: np.ndarray,
    band_indices: Sequence[int] = MODEL_BAND_INDICES,
    saturation_threshold: float = 10_000.0,
) -> float:
    """Return the non-finite, non-positive, or saturated four-band pixel fraction."""
    selected = np.asarray(image)[list(band_indices)]
    valid = np.isfinite(selected).all(axis=0)
    valid &= (selected > 0).all(axis=0)
    valid &= (selected < saturation_threshold).all(axis=0)
    return float(1.0 - valid.mean())


def observation_quality(image: np.ndarray, policy: dict[str, Any] | None = None) -> dict[str, float]:
    """Compute a transparent no-SCL spectral quality proxy for one observation."""
    policy = DEFAULT_QUALITY_POLICY if policy is None else policy
    selected = np.asarray(image)[list(MODEL_BAND_INDICES)]
    red, green, blue, nir = selected
    visible = np.stack([red, green, blue])
    visible_mean = visible.mean(axis=0)
    relative_spread = (visible.max(axis=0) - visible.min(axis=0)) / np.maximum(visible_mean, 1.0)
    denominator = np.maximum(nir + red, 1.0)
    ndvi = (nir - red) / denominator
    values = {
        "invalid_fraction": invalid_pixel_fraction(
            image,
            saturation_threshold=float(policy["invalid_nonpositive_or_saturated_threshold"]),
        ),
        "white_fraction": float(
            ((visible_mean > float(policy["white_visible_minimum"]))
             & (relative_spread < float(policy["white_relative_spread_maximum"]))).mean()
        ),
        "bright_fraction": float((visible_mean > float(policy["bright_visible_minimum"])).mean()),
        "dark_fraction": float((visible_mean < float(policy["dark_visible_maximum"])).mean()),
        "low_ndvi_bright_fraction": float(
            ((visible_mean > float(policy["low_ndvi_bright_visible_minimum"]))
             & (ndvi < float(policy["low_ndvi_maximum"]))).mean()
        ),
    }
    weights = policy["weights"]
    values["quality_score"] = float(sum(values[name] * float(weights[name]) for name in weights))
    return values


def select_temporal_observations(
    image: np.ndarray,
    dates: Sequence[int],
    quality_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select one quality-ranked observation from each temporal half.

    Crop labels are never inspected. Invalid fraction is the primary rank; ties
    are resolved by distance to the 25/75 percent temporal anchors and then date.
    """
    image = np.asarray(image)
    if image.ndim != 4 or image.shape[1] != len(PASTIS_S2_BANDS):
        raise ValueError(f"Expected T x 10 x H x W S2 data, got {image.shape}")
    if image.shape[0] != len(dates) or image.shape[0] < 2:
        raise ValueError("Dates must align with at least two S2 observations")
    date_values = [int(value) for value in dates]
    if date_values != sorted(date_values):
        raise ValueError("S2 dates must be chronological")

    quality = [observation_quality(image[index], quality_policy) for index in range(image.shape[0])]
    split = image.shape[0] // 2
    early_pool = range(0, split)
    late_pool = range(split, image.shape[0])
    early_anchor = 0.25 * (image.shape[0] - 1)
    late_anchor = 0.75 * (image.shape[0] - 1)

    def choose(pool: range, anchor: float) -> int:
        return min(
            pool,
            key=lambda index: (
                quality[index]["quality_score"],
                abs(index - anchor),
                date_values[index],
                index,
            ),
        )

    window_a = choose(early_pool, early_anchor)
    window_b = choose(late_pool, late_anchor)
    return {
        "window_a_index": window_a,
        "window_b_index": window_b,
        "window_a_date": date_values[window_a],
        "window_b_date": date_values[window_b],
        **{f"window_a_{name}": value for name, value in quality[window_a].items()},
        **{f"window_b_{name}": value for name, value in quality[window_b].items()},
        "observation_count": image.shape[0],
    }


def prepare_direction2_inputs(
    image: np.ndarray,
    selection: dict[str, Any],
    reflectance_divisor: float = 3000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the four-channel late-date and eight-channel late/early inputs."""
    if reflectance_divisor <= 0:
        raise ValueError("reflectance_divisor must be positive")
    image = np.asarray(image)
    early = image[int(selection["window_a_index"]), list(MODEL_BAND_INDICES)]
    late = image[int(selection["window_b_index"]), list(MODEL_BAND_INDICES)]
    single = np.ascontiguousarray(late.astype(np.float32) / reflectance_divisor)
    stacked = np.ascontiguousarray(np.concatenate([late, early], axis=0).astype(np.float32) / reflectance_divisor)
    return single, stacked


def reference_geometry(instance: np.ndarray, crop_semantic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build valid crop instances and a background/interior/boundary/ignore mask."""
    instance = np.asarray(instance).astype(np.int32, copy=True)
    crop_semantic = np.asarray(crop_semantic)
    if instance.shape != crop_semantic.shape:
        raise ValueError("Instance and semantic arrays must have identical shapes")
    crop = (crop_semantic > 0) & (crop_semantic < 19)
    instance[~crop] = 0
    boundary = find_boundaries(instance, connectivity=1, mode="inner", background=0) & crop
    geometry = np.zeros(crop_semantic.shape, dtype=np.uint8)
    geometry[crop] = 1
    geometry[boundary] = 2
    geometry[crop_semantic == 19] = 3
    return instance, geometry


def instance_match_records(
    reference: np.ndarray,
    predicted: np.ndarray,
    crop_semantic: np.ndarray,
    match_iou: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hungarian-match predicted components to reference parcels by mask IoU."""
    if not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in (0, 1]")
    reference = np.asarray(reference, dtype=np.int32)
    predicted = np.asarray(predicted, dtype=np.int32)
    crop_semantic = np.asarray(crop_semantic)
    if reference.shape != predicted.shape or reference.shape != crop_semantic.shape:
        raise ValueError("All masks must have identical shapes")

    reference_ids = np.unique(reference)
    reference_ids = reference_ids[reference_ids > 0]
    predicted_ids = np.unique(predicted)
    predicted_ids = predicted_ids[predicted_ids > 0]
    reference_areas = {int(identifier): int((reference == identifier).sum()) for identifier in reference_ids}
    predicted_areas = {int(identifier): int((predicted == identifier).sum()) for identifier in predicted_ids}

    iou = np.zeros((len(reference_ids), len(predicted_ids)), dtype=np.float32)
    predicted_lookup = {int(identifier): index for index, identifier in enumerate(predicted_ids)}
    for row, reference_id in enumerate(reference_ids):
        reference_mask = reference == reference_id
        overlapping = np.unique(predicted[reference_mask])
        for predicted_id in overlapping[overlapping > 0]:
            column = predicted_lookup[int(predicted_id)]
            intersection = int((reference_mask & (predicted == predicted_id)).sum())
            union = reference_areas[int(reference_id)] + predicted_areas[int(predicted_id)] - intersection
            iou[row, column] = intersection / union if union else 0.0

    assignments: dict[int, tuple[int, float]] = {}
    if iou.size:
        rows, columns = linear_sum_assignment(-iou)
        assignments = {
            int(reference_ids[row]): (int(predicted_ids[column]), float(iou[row, column]))
            for row, column in zip(rows, columns, strict=True)
        }

    records: list[dict[str, Any]] = []
    matched_ious: list[float] = []
    for reference_id in reference_ids:
        mask = reference == reference_id
        class_values, class_counts = np.unique(crop_semantic[mask], return_counts=True)
        valid = (class_values > 0) & (class_values < 19)
        class_values = class_values[valid]
        class_counts = class_counts[valid]
        crop_class = int(class_values[np.argmax(class_counts)]) if len(class_values) else None
        predicted_id, assigned_iou = assignments.get(int(reference_id), (0, 0.0))
        matched = assigned_iou >= match_iou
        if matched:
            matched_ious.append(assigned_iou)
        records.append(
            {
                "reference_instance_id": int(reference_id),
                "predicted_instance_id": predicted_id if predicted_id else None,
                "reference_area_pixels": reference_areas[int(reference_id)],
                "crop_class": crop_class,
                "assigned_iou": assigned_iou,
                "matched": matched,
            }
        )

    matched_count = len(matched_ious)
    precision = matched_count / len(predicted_ids) if len(predicted_ids) else 0.0
    recall = matched_count / len(reference_ids) if len(reference_ids) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "true_objects": int(len(reference_ids)),
        "predicted_objects": int(len(predicted_ids)),
        "matched_objects": matched_count,
        "object_precision": float(precision),
        "object_recall": float(recall),
        "object_f1": float(f1),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else float("nan"),
        "count_error": int(len(predicted_ids) - len(reference_ids)),
    }
    return records, summary
