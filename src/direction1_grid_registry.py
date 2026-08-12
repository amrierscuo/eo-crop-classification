"""Pure helpers for the Direction 1 native-grid and spatial-block registry."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PATCH_PIXELS = 128
PIXEL_SIZE_METRES = 10.0
LAMBERT93 = "EPSG:2154"


def tile_utm_crs(tile: str) -> str:
    """Map a northern-hemisphere MGRS/Sentinel-2 tile name to its UTM CRS."""
    match = re.fullmatch(r"[tT](\d{2})[A-Za-z]{3}", str(tile))
    if match is None:
        raise ValueError(f"Invalid Sentinel-2 tile identifier: {tile!r}")
    zone = int(match.group(1))
    latitude_band = str(tile)[3].upper()
    if not 1 <= zone <= 60:
        raise ValueError(f"Invalid UTM zone in tile {tile!r}")
    if latitude_band < "N":
        raise ValueError("Direction 1 currently supports northern-hemisphere PASTIS tiles only")
    return f"EPSG:{32600 + zone}"


def lambert93_anchor(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return a north-up 10 m anchor covering a tile's Lambert-93 bounds."""
    minimum_x, _, _, maximum_y = bounds
    return (
        math.floor(minimum_x / PIXEL_SIZE_METRES) * PIXEL_SIZE_METRES,
        math.ceil(maximum_y / PIXEL_SIZE_METRES) * PIXEL_SIZE_METRES,
    )


def aligned_window(
    bounds: tuple[float, float, float, float], origin_x: float, origin_y: float
) -> dict[str, int | float]:
    """Compute the outward-snapped Lambert-93 window for one patch footprint."""
    minimum_x, minimum_y, maximum_x, maximum_y = bounds
    column_offset = math.floor((minimum_x - origin_x) / PIXEL_SIZE_METRES)
    column_stop = math.ceil((maximum_x - origin_x) / PIXEL_SIZE_METRES)
    row_offset = math.floor((origin_y - maximum_y) / PIXEL_SIZE_METRES)
    row_stop = math.ceil((origin_y - minimum_y) / PIXEL_SIZE_METRES)
    width = column_stop - column_offset
    height = row_stop - row_offset
    if width <= 0 or height <= 0:
        raise ValueError("Aligned patch window must be non-empty")
    return {
        "column_offset": int(column_offset),
        "row_offset": int(row_offset),
        "width": int(width),
        "height": int(height),
        "transform_x_origin": float(origin_x + column_offset * PIXEL_SIZE_METRES),
        "transform_y_origin": float(origin_y - row_offset * PIXEL_SIZE_METRES),
    }


def block_indices(
    x: np.ndarray,
    y: np.ndarray,
    origin_x: float,
    origin_y: float,
    block_size_metres: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign centroid coordinates to a north-up tile-anchored metric block."""
    if block_size_metres <= 0:
        raise ValueError("Spatial block size must be positive")
    columns = np.floor((np.asarray(x) - origin_x) / block_size_metres).astype(np.int64)
    rows = np.floor((origin_y - np.asarray(y)) / block_size_metres).astype(np.int64)
    return columns, rows


def block_diagnostics(registry: pd.DataFrame, sizes: list[int]) -> dict[str, Any]:
    """Summarize group cardinality and official-fold collisions for each scale."""
    diagnostics: dict[str, Any] = {}
    for size in sizes:
        group_column = f"block_{size}m_id"
        groups = registry.groupby(group_column, sort=True).agg(
            patches=("patch_id", "size"),
            official_folds=("official_fold", "nunique"),
        )
        cross_fold = groups["official_folds"] > 1
        diagnostics[f"{size}m"] = {
            "block_size_metres": size,
            "groups": int(len(groups)),
            "singleton_groups": int((groups["patches"] == 1).sum()),
            "multi_patch_groups": int((groups["patches"] > 1).sum()),
            "maximum_patches_per_group": int(groups["patches"].max()),
            "cross_official_fold_groups": int(cross_fold.sum()),
            "patches_in_cross_official_fold_groups": int(
                groups.loc[cross_fold, "patches"].sum()
            ),
            "official_folds_are_group_safe": bool(not cross_fold.any()),
        }
    return diagnostics


def stratified_group_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int,
    fold_count: int = 5,
) -> dict[str, int]:
    """Assign every spatial group atomically to one deterministic stratified fold."""
    labels = np.asarray(labels)
    groups = np.asarray(groups, dtype=str)
    if len(labels) != len(groups) or not len(labels):
        raise ValueError("Labels and groups must have the same non-zero length")
    if len(np.unique(groups)) < fold_count:
        raise ValueError("There are fewer spatial groups than folds")
    splitter = StratifiedGroupKFold(
        n_splits=fold_count, shuffle=True, random_state=int(seed)
    )
    group_to_fold: dict[str, int] = {}
    seen = np.zeros(len(labels), dtype=bool)
    for fold_index, (_, test_indices) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups), start=1
    ):
        if seen[test_indices].any():
            raise RuntimeError("An observation was assigned to multiple folds")
        seen[test_indices] = True
        for group in np.unique(groups[test_indices]):
            previous = group_to_fold.setdefault(str(group), fold_index)
            if previous != fold_index:
                raise RuntimeError("A spatial group was assigned to multiple folds")
    if not seen.all() or set(group_to_fold) != set(groups):
        raise RuntimeError("Spatial fold assignment is incomplete")
    if set(group_to_fold.values()) != set(range(1, fold_count + 1)):
        raise RuntimeError("Spatial fold assignment does not populate every fold")
    return group_to_fold
