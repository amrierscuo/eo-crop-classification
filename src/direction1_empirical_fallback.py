"""Empirical, label-blind geometry perturbations for Direction 1.

The module transfers object-level error recipes measured on the frozen Rwanda
Direction 2 test tiles.  It never inspects crop classes.  Pure functions live
here so calibration, leave-one-tile-out validation, and PASTIS application use
the same implementation.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries


AREA_STRATA = ("T1_small", "T2_medium", "T3_large")


def stable_uniform(seed: int, *parts: object) -> float:
    """Return a platform-independent uniform variate in [0, 1)."""
    payload = "|".join([str(int(seed)), *(str(part) for part in parts)]).encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return integer / float(2**64)


def area_edges(areas: Iterable[int], strata: int = 3) -> list[float]:
    values = np.asarray(list(areas), dtype=float)
    if values.size == 0:
        raise ValueError("At least one reference area is required")
    return [float(value) for value in np.quantile(values, np.linspace(0.0, 1.0, strata + 1))]


def area_stratum(area: int | float, edges: list[float]) -> int:
    if len(edges) < 3:
        raise ValueError("Area edges must describe at least two strata")
    return int(np.searchsorted(np.asarray(edges[1:-1]), float(area), side="right"))


def _positive_ids(array: np.ndarray) -> np.ndarray:
    identifiers = np.unique(array)
    return identifiers[identifiers > 0]


def _iou_matrix(
    reference: np.ndarray,
    predicted: np.ndarray,
    reference_ids: np.ndarray,
    predicted_ids: np.ndarray,
) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    reference_areas = {int(identifier): int((reference == identifier).sum()) for identifier in reference_ids}
    predicted_areas = {int(identifier): int((predicted == identifier).sum()) for identifier in predicted_ids}
    matrix = np.zeros((len(reference_ids), len(predicted_ids)), dtype=np.float64)
    predicted_lookup = {int(identifier): index for index, identifier in enumerate(predicted_ids)}
    for row, reference_id in enumerate(reference_ids):
        reference_mask = reference == reference_id
        overlapping = np.unique(predicted[reference_mask])
        for predicted_id in overlapping[overlapping > 0]:
            column = predicted_lookup[int(predicted_id)]
            intersection = int((reference_mask & (predicted == predicted_id)).sum())
            union = reference_areas[int(reference_id)] + predicted_areas[int(predicted_id)] - intersection
            matrix[row, column] = intersection / union if union else 0.0
    return matrix, reference_areas, predicted_areas


def describe_condition_tile(
    reference: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    source_tile: str,
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """Extract per-reference recipes and object totals from one tile."""
    reference = np.asarray(reference, dtype=np.int32).copy()
    predicted = np.asarray(predicted, dtype=np.int32).copy()
    valid = np.asarray(valid, dtype=bool)
    reference[~valid] = 0
    predicted[~valid] = 0
    reference_ids = _positive_ids(reference)
    predicted_ids = _positive_ids(predicted)
    matrix, reference_areas, predicted_areas = _iou_matrix(
        reference, predicted, reference_ids, predicted_ids
    )

    assignments: dict[int, tuple[int, float]] = {}
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        assignments = {
            int(reference_ids[row]): (int(predicted_ids[column]), float(matrix[row, column]))
            for row, column in zip(rows, columns, strict=True)
        }

    centroids_reference = {
        int(identifier): np.asarray(ndimage.center_of_mass(reference == identifier), dtype=float)
        for identifier in reference_ids
    }
    centroids_predicted = {
        int(identifier): np.asarray(ndimage.center_of_mass(predicted == identifier), dtype=float)
        for identifier in predicted_ids
    }
    accepted_predicted: set[int] = set()
    recipes: list[dict[str, Any]] = []
    matched_ious: list[float] = []
    for row, reference_id_raw in enumerate(reference_ids):
        reference_id = int(reference_id_raw)
        assigned_id, assigned_iou = assignments.get(reference_id, (0, 0.0))
        matched = bool(assigned_id and assigned_iou >= match_iou)
        if matched:
            recipe_id = assigned_id
            recipe_iou = assigned_iou
            accepted_predicted.add(assigned_id)
            matched_ious.append(assigned_iou)
        elif matrix.shape[1] and float(matrix[row].max()) > 0.0:
            best_column = int(np.argmax(matrix[row]))
            recipe_id = int(predicted_ids[best_column])
            recipe_iou = min(float(matrix[row, best_column]), float(np.nextafter(match_iou, 0.0)))
        else:
            recipe_id = 0
            recipe_iou = 0.0

        area = reference_areas[reference_id]
        if recipe_id:
            predicted_area = predicted_areas[recipe_id]
            displacement = (centroids_predicted[recipe_id] - centroids_reference[reference_id]) / math.sqrt(area)
            area_ratio = predicted_area / area
            active = True
        else:
            displacement = np.asarray([0.0, 0.0])
            area_ratio = 0.0
            active = False
        recipes.append(
            {
                "source_tile": str(source_tile),
                "source_reference_id": reference_id,
                "reference_area": int(area),
                "matched": matched,
                "active": active,
                "iou": float(recipe_iou),
                "area_ratio": float(area_ratio),
                "dy_normalized": float(displacement[0]),
                "dx_normalized": float(displacement[1]),
            }
        )

    median_reference_area = float(np.median(list(reference_areas.values()))) if reference_areas else 1.0
    spurious_ratios = [
        float(predicted_areas[int(identifier)] / median_reference_area)
        for identifier in predicted_ids
        if int(identifier) not in accepted_predicted
    ]
    matched = len(matched_ious)
    precision = matched / len(predicted_ids) if len(predicted_ids) else 0.0
    recall = matched / len(reference_ids) if len(reference_ids) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    boundary = _boundary_counts(reference, predicted, valid)
    return {
        "source_tile": str(source_tile),
        "recipes": recipes,
        "spurious_area_ratios": spurious_ratios,
        "summary": {
            "true_objects": int(len(reference_ids)),
            "predicted_objects": int(len(predicted_ids)),
            "matched_objects": int(matched),
            "object_precision": float(precision),
            "object_recall": float(recall),
            "object_f1": float(f1),
            "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else float("nan"),
            **boundary,
        },
    }


def _quantile_limits(values: list[float], default: tuple[float, float]) -> list[float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 4:
        return [float(default[0]), float(default[1])]
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def fit_empirical_model(tile_descriptions: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    """Fit a compact empirical distribution with relative-area strata."""
    recipes = [recipe.copy() for tile in tile_descriptions for recipe in tile["recipes"]]
    if not recipes:
        raise ValueError("Cannot fit an empirical model without reference objects")
    edges = area_edges(recipe["reference_area"] for recipe in recipes)
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {}
    rates: list[float] = []
    for index, label in enumerate(AREA_STRATA):
        subset = [recipe for recipe in recipes if area_stratum(recipe["reference_area"], edges) == index]
        matched = [recipe for recipe in subset if recipe["matched"]]
        unmatched = [recipe for recipe in subset if not recipe["matched"]]
        pools[label] = {"matched": matched, "unmatched": unmatched}
        rates.append(len(matched) / len(subset) if subset else 0.0)
    global_matched = [recipe for recipe in recipes if recipe["matched"]]
    global_unmatched = [recipe for recipe in recipes if not recipe["matched"]]
    true_total = sum(int(tile["summary"]["true_objects"]) for tile in tile_descriptions)
    predicted_total = sum(int(tile["summary"]["predicted_objects"]) for tile in tile_descriptions)
    boundary_precision_hits = sum(
        int(tile["summary"]["boundary_precision_hits"]) for tile in tile_descriptions
    )
    boundary_recall_hits = sum(
        int(tile["summary"]["boundary_recall_hits"]) for tile in tile_descriptions
    )
    boundary_predicted = sum(
        int(tile["summary"]["boundary_predicted_pixels"]) for tile in tile_descriptions
    )
    boundary_true = sum(int(tile["summary"]["boundary_true_pixels"]) for tile in tile_descriptions)
    boundary_precision = boundary_precision_hits / boundary_predicted if boundary_predicted else 0.0
    boundary_recall = boundary_recall_hits / boundary_true if boundary_true else 0.0
    boundary_target = (
        2.0 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall
        else 0.0
    )
    spurious = [float(value) for tile in tile_descriptions for value in tile["spurious_area_ratios"]]
    positive = [recipe for recipe in recipes if recipe["active"]]
    return {
        "model_version": 1,
        "condition": str(condition),
        "source_tiles": sorted(str(tile["source_tile"]) for tile in tile_descriptions),
        "source_area_edges": edges,
        "area_strata": list(AREA_STRATA),
        "match_rates": rates,
        "predicted_reference_count_ratio": float(predicted_total / true_total),
        "instance_boundary_f1_tol1_target": float(boundary_target),
        "pools": pools,
        "global_pools": {"matched": global_matched, "unmatched": global_unmatched},
        "spurious_area_ratios": spurious or [0.1],
        "limits": {
            "area_ratio": _quantile_limits([recipe["area_ratio"] for recipe in positive], (0.1, 4.0)),
            "dy_normalized": _quantile_limits([recipe["dy_normalized"] for recipe in positive], (-1.0, 1.0)),
            "dx_normalized": _quantile_limits([recipe["dx_normalized"] for recipe in positive], (-1.0, 1.0)),
            "spurious_area_ratio": _quantile_limits(spurious, (0.02, 1.0)),
        },
        "support": {
            "reference_objects": int(true_total),
            "predicted_objects": int(predicted_total),
            "matched_objects": int(sum(recipe["matched"] for recipe in recipes)),
            "reference_objects_per_stratum": [
                int(sum(area_stratum(recipe["reference_area"], edges) == index for recipe in recipes))
                for index in range(len(AREA_STRATA))
            ],
        },
    }


def _translate_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    height, width = mask.shape
    output = np.zeros_like(mask, dtype=bool)
    source_y0 = max(0, -dy)
    source_y1 = min(height, height - dy)
    source_x0 = max(0, -dx)
    source_x1 = min(width, width - dx)
    if source_y1 <= source_y0 or source_x1 <= source_x0:
        return output
    output[source_y0 + dy : source_y1 + dy, source_x0 + dx : source_x1 + dx] = mask[
        source_y0:source_y1, source_x0:source_x1
    ]
    return output


def _select_by_score(candidate: np.ndarray, score: np.ndarray, count: int) -> np.ndarray:
    output = np.zeros(candidate.shape, dtype=bool)
    indices = np.flatnonzero(candidate)
    if count <= 0 or indices.size == 0:
        return output
    count = min(int(count), int(indices.size))
    candidate_scores = score.ravel()[indices]
    order = np.lexsort((indices, -candidate_scores))[:count]
    output.ravel()[indices[order]] = True
    return output


def recipe_mask(
    reference_mask: np.ndarray,
    valid: np.ndarray,
    recipe: dict[str, Any],
    expected_match: bool,
    limits: dict[str, list[float]],
    match_iou: float = 0.5,
) -> np.ndarray:
    """Transfer one recipe while preserving its target area and IoU."""
    reference_mask = np.asarray(reference_mask, dtype=bool) & np.asarray(valid, dtype=bool)
    if not recipe["active"] or not reference_mask.any():
        return np.zeros(reference_mask.shape, dtype=bool)
    reference_area = int(reference_mask.sum())
    ratio = float(np.clip(recipe["area_ratio"], *limits["area_ratio"]))
    predicted_area = int(np.clip(round(reference_area * ratio), 1, int(valid.sum())))
    target_iou = float(recipe["iou"])
    if expected_match:
        target_iou = max(target_iou, float(np.nextafter(match_iou, 1.0)))
    else:
        target_iou = min(target_iou, float(np.nextafter(match_iou, 0.0)))

    outside_available = int((valid & ~reference_mask).sum())
    minimum_intersection = max(0, predicted_area - outside_available)
    maximum_intersection = min(reference_area, predicted_area)
    intersection = int(round(target_iou * (reference_area + predicted_area) / (1.0 + target_iou)))
    intersection = int(np.clip(intersection, minimum_intersection, maximum_intersection))
    achieved = intersection / (reference_area + predicted_area - intersection)
    if expected_match:
        while intersection < maximum_intersection and achieved < match_iou:
            intersection += 1
            achieved = intersection / (reference_area + predicted_area - intersection)
    else:
        while intersection > minimum_intersection and achieved >= match_iou:
            intersection -= 1
            achieved = intersection / (reference_area + predicted_area - intersection)

    scale = math.sqrt(reference_area)
    dy = int(round(float(np.clip(recipe["dy_normalized"], *limits["dy_normalized"])) * scale))
    dx = int(round(float(np.clip(recipe["dx_normalized"], *limits["dx_normalized"])) * scale))
    shifted = _translate_mask(reference_mask, dy, dx) & valid
    if not shifted.any():
        shifted = reference_mask.copy()
    distance_to_shifted = ndimage.distance_transform_edt(~shifted)
    shifted_depth = ndimage.distance_transform_edt(shifted)
    reference_depth = ndimage.distance_transform_edt(reference_mask)
    inside_score = -distance_to_shifted + 4.0 * shifted.astype(float) + 0.05 * reference_depth
    outside_score = -distance_to_shifted + 0.05 * shifted_depth
    inside = _select_by_score(reference_mask, inside_score, intersection)
    outside = _select_by_score(valid & ~reference_mask, outside_score, predicted_area - intersection)
    return inside | outside


def _pick_recipe(
    model: dict[str, Any], stratum: int, matched: bool, seed: int, target_key: object, reference_id: int
) -> dict[str, Any]:
    kind = "matched" if matched else "unmatched"
    pool = model["pools"][AREA_STRATA[stratum]][kind]
    if not pool:
        pool = model["global_pools"][kind]
    if not pool:
        pool = model["global_pools"]["unmatched" if matched else "matched"]
    if not pool:
        raise RuntimeError("Empirical model contains no recipes")
    variate = stable_uniform(seed, target_key, reference_id, model["condition"], kind, "recipe")
    return pool[min(int(variate * len(pool)), len(pool) - 1)]


def _degrade_boundary_to_target(
    reference: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    protected_ids: set[int],
    target_f1: float,
    seed: int,
    target_key: object,
    condition: str,
) -> tuple[np.ndarray, float, int]:
    """Add deterministic interior boundary defects until the empirical F1 is reached.

    Matched objects are protected. Holes are introduced only inside unmatched or
    spurious components and never delete their outer one-pixel shell, preserving
    object totals and the paired matched support.
    """
    output = predicted.copy()
    current = float(_boundary_counts(reference, output, valid)["instance_boundary_f1_tol1"])
    if current <= target_f1:
        return output, current, 0
    unprotected = (output > 0) & ~np.isin(output, list(protected_ids))
    depth = ndimage.distance_transform_edt(output > 0)
    candidates = np.flatnonzero(unprotected & (depth >= 2.0) & valid)
    if candidates.size == 0:
        return output, current, 0
    digest = hashlib.sha256(
        f"{seed}|{target_key}|{condition}|boundary_defects".encode("utf-8")
    ).digest()
    offset = np.uint64(int.from_bytes(digest[:8], "big"))
    scores = (candidates.astype(np.uint64) * np.uint64(11400714819323198485) + offset)
    candidates = candidates[np.argsort(scores, kind="stable")]
    maximum = min(int(candidates.size), max(1, int(round(0.15 * (output > 0).sum()))))

    def trial(count: int) -> tuple[np.ndarray, float]:
        candidate_output = output.copy()
        candidate_output.ravel()[candidates[:count]] = 0
        value = float(
            _boundary_counts(reference, candidate_output, valid)["instance_boundary_f1_tol1"]
        )
        return candidate_output, value

    high = 1
    high_output, high_value = trial(high)
    while high < maximum and high_value > target_f1:
        high = min(maximum, high * 2)
        high_output, high_value = trial(high)
    if high_value > target_f1:
        return high_output, high_value, high
    low = high // 2
    best_output, best_value, best_count = high_output, high_value, high
    while low + 1 < high:
        middle = (low + high) // 2
        middle_output, middle_value = trial(middle)
        if abs(middle_value - target_f1) < abs(best_value - target_f1):
            best_output, best_value, best_count = middle_output, middle_value, middle
        if middle_value > target_f1:
            low = middle
        else:
            high = middle
    low_output, low_value = trial(low)
    if abs(low_value - target_f1) < abs(best_value - target_f1):
        best_output, best_value, best_count = low_output, low_value, low
    return best_output, best_value, best_count


def generate_perturbed_instances(
    reference: np.ndarray,
    valid: np.ndarray,
    model: dict[str, Any],
    target_area_edges: list[float],
    seed: int,
    target_key: object,
    match_iou: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate one deterministic, condition-specific instance raster."""
    reference = np.asarray(reference, dtype=np.int32).copy()
    valid = np.asarray(valid, dtype=bool)
    reference[~valid] = 0
    reference_ids = _positive_ids(reference)
    objects: list[dict[str, Any]] = []
    for reference_id_raw in reference_ids:
        reference_id = int(reference_id_raw)
        mask = reference == reference_id
        stratum = area_stratum(int(mask.sum()), target_area_edges)
        support_u = stable_uniform(seed, target_key, reference_id, "shared_support")
        expected_match = support_u < float(model["match_rates"][stratum])
        recipe = _pick_recipe(model, stratum, expected_match, seed, target_key, reference_id)
        transformed = recipe_mask(mask, valid, recipe, expected_match, model["limits"], match_iou)
        if transformed.any():
            objects.append(
                {
                    "reference_id": reference_id,
                    "expected_match": expected_match,
                    "target_iou": float(recipe["iou"]),
                    "mask": transformed,
                }
            )

    desired_count = int(round(float(model["predicted_reference_count_ratio"]) * len(reference_ids)))
    expected_matches = sum(item["expected_match"] for item in objects)
    desired_count = max(desired_count, expected_matches)
    if len(objects) > desired_count:
        objects = sorted(
            objects,
            key=lambda item: (
                not item["expected_match"],
                -item["target_iou"],
                item["reference_id"],
            ),
        )[:desired_count]

    output = np.zeros(reference.shape, dtype=np.int32)
    next_identifier = 1
    retained_expected_matches = 0
    protected_ids: set[int] = set()
    for item in sorted(
        objects,
        key=lambda value: (
            not value["expected_match"],
            -value["target_iou"],
            value["reference_id"],
        ),
    ):
        free_mask = item["mask"] & valid & (output == 0)
        if not free_mask.any():
            continue
        output[free_mask] = next_identifier
        if item["expected_match"]:
            protected_ids.add(next_identifier)
        next_identifier += 1
        retained_expected_matches += int(item["expected_match"])

    current_count = next_identifier - 1
    spurious_needed = max(0, desired_count - current_count)
    free = valid & (output == 0)
    reference_areas = [int((reference == identifier).sum()) for identifier in reference_ids]
    median_reference_area = float(np.median(reference_areas)) if reference_areas else 4.0
    spurious_pool = model["spurious_area_ratios"]
    spurious_limits = model["limits"]["spurious_area_ratio"]
    spurious_created = 0
    for position in range(spurious_needed):
        available = np.flatnonzero(free)
        if available.size == 0:
            break
        u_area = stable_uniform(seed, target_key, model["condition"], position, "spurious_area")
        ratio = float(spurious_pool[min(int(u_area * len(spurious_pool)), len(spurious_pool) - 1)])
        ratio = float(np.clip(ratio, *spurious_limits))
        target_area = int(np.clip(round(ratio * median_reference_area), 1, available.size))
        u_center = stable_uniform(seed, target_key, model["condition"], position, "spurious_center")
        center_index = int(available[min(int(u_center * available.size), available.size - 1)])
        center_y, center_x = np.unravel_index(center_index, free.shape)
        yy, xx = np.indices(free.shape)
        distance = (yy - center_y) ** 2 + (xx - center_x) ** 2
        selected = _select_by_score(free, -distance.astype(float), target_area)
        if not selected.any():
            continue
        output[selected] = next_identifier
        free[selected] = False
        next_identifier += 1
        spurious_created += 1

    output, realized_boundary_f1, boundary_defect_pixels = _degrade_boundary_to_target(
        reference,
        output,
        valid,
        protected_ids,
        float(model["instance_boundary_f1_tol1_target"]),
        seed,
        target_key,
        str(model["condition"]),
    )

    return output, {
        "reference_objects": int(len(reference_ids)),
        "desired_predicted_objects": int(desired_count),
        "generated_predicted_objects": int(next_identifier - 1),
        "expected_matched_objects_before_collision": int(expected_matches),
        "retained_expected_matched_objects": int(retained_expected_matches),
        "spurious_objects": int(spurious_created),
        "boundary_f1_target": float(model["instance_boundary_f1_tol1_target"]),
        "boundary_f1_after_defects": float(realized_boundary_f1),
        "boundary_defect_pixels": int(boundary_defect_pixels),
    }


def _boundary_counts(
    reference: np.ndarray, predicted: np.ndarray, valid: np.ndarray, tolerance: int = 1
) -> dict[str, int | float]:
    truth = find_boundaries(reference, connectivity=1, mode="inner", background=0) & valid
    estimate = find_boundaries(predicted, connectivity=1, mode="inner", background=0) & valid
    structure = ndimage.generate_binary_structure(2, 2)
    dilated_truth = ndimage.binary_dilation(truth, structure=structure, iterations=tolerance) & valid
    dilated_estimate = ndimage.binary_dilation(estimate, structure=structure, iterations=tolerance) & valid
    precision_hits = int((estimate & dilated_truth).sum())
    recall_hits = int((truth & dilated_estimate).sum())
    predicted_pixels = int(estimate.sum())
    true_pixels = int(truth.sum())
    precision = precision_hits / predicted_pixels if predicted_pixels else (1.0 if true_pixels == 0 else 0.0)
    recall = recall_hits / true_pixels if true_pixels else (1.0 if predicted_pixels == 0 else 0.0)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "boundary_precision_hits": precision_hits,
        "boundary_recall_hits": recall_hits,
        "boundary_predicted_pixels": predicted_pixels,
        "boundary_true_pixels": true_pixels,
        "instance_boundary_f1_tol1": float(f1),
    }


def evaluate_instance_maps(
    reference: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    target_area_edges: list[float],
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """Evaluate explicit instance IDs and return mergeable counts."""
    description = describe_condition_tile(reference, predicted, valid, source_tile="target", match_iou=match_iou)
    summary = description["summary"].copy()
    matched_ious = [recipe["iou"] for recipe in description["recipes"] if recipe["matched"]]
    strata = []
    for index, label in enumerate(AREA_STRATA):
        subset = [
            recipe
            for recipe in description["recipes"]
            if area_stratum(recipe["reference_area"], target_area_edges) == index
        ]
        strata.append(
            {
                "area_stratum": label,
                "reference_objects": int(len(subset)),
                "matched_objects": int(sum(recipe["matched"] for recipe in subset)),
            }
        )
    return {
        **summary,
        "matched_iou_sum": float(sum(matched_ious)),
        "area_strata": strata,
        **_boundary_counts(np.asarray(reference), np.asarray(predicted), np.asarray(valid, dtype=bool)),
        "match_records": description["recipes"],
    }


def aggregate_evaluations(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    if not evaluations:
        raise ValueError("At least one evaluation is required")
    true_objects = sum(int(item["true_objects"]) for item in evaluations)
    predicted_objects = sum(int(item["predicted_objects"]) for item in evaluations)
    matched_objects = sum(int(item["matched_objects"]) for item in evaluations)
    precision = matched_objects / predicted_objects if predicted_objects else 0.0
    recall = matched_objects / true_objects if true_objects else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    precision_hits = sum(int(item["boundary_precision_hits"]) for item in evaluations)
    recall_hits = sum(int(item["boundary_recall_hits"]) for item in evaluations)
    boundary_predicted = sum(int(item["boundary_predicted_pixels"]) for item in evaluations)
    boundary_true = sum(int(item["boundary_true_pixels"]) for item in evaluations)
    boundary_precision = precision_hits / boundary_predicted if boundary_predicted else 0.0
    boundary_recall = recall_hits / boundary_true if boundary_true else 0.0
    boundary_f1 = (
        2.0 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall
        else 0.0
    )
    strata: dict[str, dict[str, int | float]] = {}
    for label in AREA_STRATA:
        reference_count = sum(
            int(row["reference_objects"])
            for item in evaluations
            for row in item["area_strata"]
            if row["area_stratum"] == label
        )
        matched_count = sum(
            int(row["matched_objects"])
            for item in evaluations
            for row in item["area_strata"]
            if row["area_stratum"] == label
        )
        strata[label] = {
            "reference_objects": reference_count,
            "matched_objects": matched_count,
            "object_recall": matched_count / reference_count if reference_count else 0.0,
        }
    return {
        "tiles": int(len(evaluations)),
        "true_objects": int(true_objects),
        "predicted_objects": int(predicted_objects),
        "matched_objects": int(matched_objects),
        "object_precision": float(precision),
        "object_recall": float(recall),
        "object_f1": float(f1),
        "mean_matched_iou": (
            float(sum(float(item["matched_iou_sum"]) for item in evaluations) / matched_objects)
            if matched_objects
            else float("nan")
        ),
        "predicted_reference_count_ratio": float(predicted_objects / true_objects) if true_objects else 0.0,
        "instance_boundary_f1_tol1": float(boundary_f1),
        "area_strata": strata,
    }
