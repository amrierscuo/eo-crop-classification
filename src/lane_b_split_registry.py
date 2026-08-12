"""Create and validate frozen spatial-fold registries for Lane B experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


REGISTRY_VERSION = "lane_b_frozen_spatial_splits_v1"


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def stable_sequence_hash(values: np.ndarray | list[Any]) -> str:
    normalized = [_json_value(value) for value in np.asarray(values).tolist()]
    payload = json.dumps(
        normalized, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def geometry_hash(ids: np.ndarray, parcels: gpd.GeoDataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(stable_sequence_hash(ids).encode("ascii"))
    for geometry in parcels.geometry:
        digest.update(geometry.wkb)
    return digest.hexdigest()


def spatial_groups(
    parcels: gpd.GeoDataFrame,
    block_size_metres: float,
    group_crs: str = "EPSG:2154",
) -> np.ndarray:
    if block_size_metres <= 0:
        raise ValueError("Spatial block size must be positive.")
    if parcels.crs is None:
        raise ValueError("Parcel layer has no CRS.")
    projected = parcels.to_crs(group_crs)
    centroids = projected.geometry.centroid
    block_x = np.floor(centroids.x.to_numpy() / block_size_metres).astype(np.int64)
    block_y = np.floor(centroids.y.to_numpy() / block_size_metres).astype(np.int64)
    return np.asarray(
        [f"{x}_{y}" for x, y in zip(block_x, block_y)], dtype=str
    )


def validate_fold_assignment(
    groups: np.ndarray, fold_by_parcel: np.ndarray, fold_count: int
) -> list[dict[str, int]]:
    groups = np.asarray(groups, dtype=str)
    assignment = np.asarray(fold_by_parcel, dtype=np.int64)
    if len(groups) != len(assignment):
        raise ValueError("Group and fold-assignment lengths differ.")
    if fold_count < 2:
        raise ValueError("At least two folds are required.")
    if np.any((assignment < 0) | (assignment >= fold_count)):
        raise ValueError("Fold assignment contains an out-of-range value.")
    if set(np.unique(assignment)) != set(range(fold_count)):
        raise ValueError("Every declared fold must contain at least one parcel.")

    fold_reports = []
    for fold_index in range(fold_count):
        test = assignment == fold_index
        train_groups = set(groups[~test])
        test_groups = set(groups[test])
        if train_groups & test_groups:
            raise ValueError("A spatial group is assigned to multiple folds.")
        fold_reports.append(
            {
                "fold": fold_index,
                "train_count": int((~test).sum()),
                "test_count": int(test.sum()),
                "train_group_count": len(train_groups),
                "test_group_count": len(test_groups),
            }
        )
    return fold_reports


def build_fold_assignments(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    seeds: list[int],
    fold_count: int,
) -> list[dict[str, Any]]:
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique.")
    if len(np.unique(groups)) < fold_count:
        raise ValueError("There are fewer spatial groups than folds.")
    assignments = []
    for seed in seeds:
        splitter = StratifiedGroupKFold(
            n_splits=fold_count, shuffle=True, random_state=seed
        )
        fold_by_parcel = np.full(len(labels), -1, dtype=np.int16)
        for fold_index, (_, test_indices) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            if np.any(fold_by_parcel[test_indices] >= 0):
                raise RuntimeError("A parcel was assigned to more than one test fold.")
            fold_by_parcel[test_indices] = fold_index
        fold_reports = validate_fold_assignment(groups, fold_by_parcel, fold_count)
        assignments.append(
            {
                "seed": int(seed),
                "fold_by_parcel": fold_by_parcel.astype(int).tolist(),
                "folds": fold_reports,
            }
        )
    return assignments


def build_registry(
    ids: np.ndarray,
    labels: np.ndarray,
    parcels: gpd.GeoDataFrame,
    groups: np.ndarray,
    *,
    group_crs: str,
    block_size_metres: float,
    seeds: list[int],
    fold_count: int,
    minimum_class_count: int,
    source_parcel_count: int,
    included_class_counts: dict[str, int],
    excluded_class_counts: dict[str, int],
) -> dict[str, Any]:
    ids = np.asarray(ids)
    labels = np.asarray(labels)
    groups = np.asarray(groups, dtype=str)
    if not (len(ids) == len(labels) == len(groups) == len(parcels)):
        raise ValueError("IDs, labels, geometries and groups must have equal length.")
    assignments = build_fold_assignments(
        labels, groups, seeds=seeds, fold_count=fold_count
    )
    return {
        "version": REGISTRY_VERSION,
        "status": "frozen",
        "group_crs": group_crs,
        "block_size_metres": float(block_size_metres),
        "fold_count": int(fold_count),
        "seeds": [int(seed) for seed in seeds],
        "minimum_class_count": int(minimum_class_count),
        "source_parcel_count": int(source_parcel_count),
        "evaluated_parcel_count": int(len(ids)),
        "included_class_counts": included_class_counts,
        "excluded_class_counts": excluded_class_counts,
        "parcel_ids": [_json_value(value) for value in ids.tolist()],
        "parcel_ids_sha256": stable_sequence_hash(ids),
        "labels_sha256": stable_sequence_hash(labels),
        "groups": groups.tolist(),
        "groups_sha256": stable_sequence_hash(groups),
        "geometry_sha256": geometry_hash(ids, parcels),
        "spatial_group_count": int(len(np.unique(groups))),
        "assignments": assignments,
    }


def validate_registry(
    registry: dict[str, Any],
    ids: np.ndarray,
    labels: np.ndarray,
    parcels: gpd.GeoDataFrame,
    groups: np.ndarray,
) -> None:
    if registry.get("version") != REGISTRY_VERSION:
        raise ValueError("Unsupported split-registry version.")
    if registry.get("status") != "frozen":
        raise ValueError("Split registry is not marked frozen.")
    expected_ids = [_json_value(value) for value in np.asarray(ids).tolist()]
    if registry.get("parcel_ids") != expected_ids:
        raise ValueError("Parcel IDs do not match the frozen registry order.")
    checks = {
        "parcel_ids_sha256": stable_sequence_hash(ids),
        "labels_sha256": stable_sequence_hash(labels),
        "groups_sha256": stable_sequence_hash(groups),
        "geometry_sha256": geometry_hash(np.asarray(ids), parcels),
    }
    for field, expected in checks.items():
        if registry.get(field) != expected:
            raise ValueError(f"Frozen registry mismatch: {field}.")
    fold_count = int(registry["fold_count"])
    assignments = registry.get("assignments", [])
    if [entry.get("seed") for entry in assignments] != registry.get("seeds"):
        raise ValueError("Registry seed list and assignments disagree.")
    for entry in assignments:
        validate_fold_assignment(
            np.asarray(groups, dtype=str),
            np.asarray(entry["fold_by_parcel"], dtype=np.int64),
            fold_count,
        )


def registry_fold_indices(
    registry: dict[str, Any], seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    matches = [entry for entry in registry["assignments"] if entry["seed"] == seed]
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen assignment for seed {seed}.")
    assignment = np.asarray(matches[0]["fold_by_parcel"], dtype=np.int64)
    return [
        (np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold))
        for fold in range(int(registry["fold_count"]))
    ]


def build_registry_from_files(
    reference_features: str | Path,
    parcels_path: str | Path,
    *,
    id_column: str,
    label_column: str,
    group_crs: str,
    block_size_metres: float,
    seeds: list[int],
    fold_count: int,
    minimum_class_count: int,
) -> dict[str, Any]:
    with np.load(Path(reference_features), allow_pickle=False) as archive:
        feature_ids = archive["ids"]
    parcels = gpd.read_file(parcels_path)
    if parcels[id_column].duplicated().any():
        raise ValueError(f"Duplicate parcel IDs: {id_column}")
    indexed = parcels.set_index(id_column)
    try:
        ordered = indexed.loc[feature_ids]
    except KeyError as error:
        raise ValueError("Feature IDs are missing from the parcel layer.") from error

    labels_all = ordered[label_column].to_numpy()
    counts = pd.Series(labels_all).value_counts().sort_index()
    included_classes = counts[counts >= minimum_class_count].index.to_numpy()
    included = np.isin(labels_all, included_classes)
    ids = feature_ids[included]
    labels = labels_all[included]
    filtered = gpd.GeoDataFrame(
        {id_column: ids, label_column: labels},
        geometry=ordered.geometry.to_numpy()[included],
        crs=parcels.crs,
    )
    groups = spatial_groups(filtered, block_size_metres, group_crs)
    included_counts = {
        str(_json_value(class_id)): int(count)
        for class_id, count in zip(*np.unique(labels, return_counts=True))
    }
    excluded_counts = {
        str(_json_value(class_id)): int(count)
        for class_id, count in counts[counts < minimum_class_count].items()
    }
    return build_registry(
        ids,
        labels,
        filtered,
        groups,
        group_crs=group_crs,
        block_size_metres=block_size_metres,
        seeds=seeds,
        fold_count=fold_count,
        minimum_class_count=minimum_class_count,
        source_parcel_count=len(feature_ids),
        included_class_counts=included_counts,
        excluded_class_counts=excluded_counts,
    )


def write_registry(registry: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != registry:
            raise FileExistsError(
                f"Refusing to overwrite a different frozen registry: {path}"
            )
        return path
    path.write_text(
        json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def load_registry(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
