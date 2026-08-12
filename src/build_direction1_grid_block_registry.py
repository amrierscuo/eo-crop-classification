"""Build the frozen native-grid, Lambert-93-window and 1/2/5 km block registry."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.ops import transform

from direction1_grid_registry import (
    LAMBERT93,
    PATCH_PIXELS,
    PIXEL_SIZE_METRES,
    aligned_window,
    block_diagnostics,
    block_indices,
    lambert93_anchor,
    tile_utm_crs,
)
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_DATA_AUDIT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_download"
    / "PASTIS_R_DATA_AUDIT.json"
)
DEFAULT_GEOMETRY_DECISION = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_geometry"
    / "FULL_GEOMETRY_DECISION.json"
)
DEFAULT_METADATA = (
    PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R" / "metadata.geojson"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "grid_block_registry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-audit", type=Path, default=DEFAULT_DATA_AUDIT)
    parser.add_argument("--geometry-decision", type=Path, default=DEFAULT_GEOMETRY_DECISION)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def native_bounds(geometry: Any, target_crs: str) -> tuple[float, float, float, float]:
    transformer = Transformer.from_crs(LAMBERT93, target_crs, always_xy=True)
    return tuple(float(value) for value in transform(transformer.transform, geometry).bounds)


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    audit = load_json(args.data_audit)
    geometry = load_json(args.geometry_decision)
    expected_patches = int(config["datasets"]["primary"]["expected_scale"]["patches"])
    if audit.get("status") != "verified" or int(audit["metadata"]["patches"]) != expected_patches:
        raise RuntimeError("Verified full PASTIS-R data audit is required")
    if geometry.get("status") != "full_geometry_complete" or int(geometry["patches"]) != expected_patches:
        raise RuntimeError("Completed full geometry decision is required")

    metadata = gpd.read_file(args.metadata)
    if str(metadata.crs).upper() != LAMBERT93:
        raise RuntimeError(f"Metadata CRS {metadata.crs} != {LAMBERT93}")
    if len(metadata) != expected_patches or metadata["ID_PATCH"].duplicated().any():
        raise RuntimeError("Metadata patch IDs are incomplete or duplicated")

    protocol = config["frozen_protocol"]["spatial_blocks"]
    sizes = sorted(
        {
            int(value)
            for value in (
                protocol["primary_metres"] + protocol["secondary_sensitivity_metres"]
            )
        }
    )
    tile_origins: dict[str, Any] = {}
    for tile, subset in metadata.groupby("TILE", sort=True):
        target_crs = tile_utm_crs(str(tile))
        origin_x, origin_y = lambert93_anchor(tuple(float(value) for value in subset.total_bounds))
        native = np.asarray(
            [native_bounds(item, target_crs) for item in subset.geometry], dtype=float
        )
        widths = native[:, 2] - native[:, 0]
        heights = native[:, 3] - native[:, 1]
        width_error = np.abs(widths - PATCH_PIXELS * PIXEL_SIZE_METRES)
        height_error = np.abs(heights - PATCH_PIXELS * PIXEL_SIZE_METRES)
        phase_x = np.mod(native[:, 0], PIXEL_SIZE_METRES)
        phase_y = np.mod(native[:, 3], PIXEL_SIZE_METRES)
        tile_origins[str(tile)] = {
            "native_crs": target_crs,
            "patches": int(len(subset)),
            "native_pixel_size_metres": PIXEL_SIZE_METRES,
            "native_patch_shape": [PATCH_PIXELS, PATCH_PIXELS],
            "native_x_phase_metres": float(np.median(phase_x)),
            "native_y_phase_metres": float(np.median(phase_y)),
            "maximum_native_width_error_metres": float(width_error.max()),
            "maximum_native_height_error_metres": float(height_error.max()),
            "maximum_native_x_phase_deviation_metres": float(
                np.max(np.abs(phase_x - np.median(phase_x)))
            ),
            "maximum_native_y_phase_deviation_metres": float(
                np.max(np.abs(phase_y - np.median(phase_y)))
            ),
            "lambert93_anchor_x": origin_x,
            "lambert93_anchor_y": origin_y,
            "lambert93_pixel_size_metres": PIXEL_SIZE_METRES,
        }

    rows: list[dict[str, Any]] = []
    for _, item in metadata.sort_values(["Fold", "ID_PATCH"]).iterrows():
        patch_id = int(item["ID_PATCH"])
        tile = str(item["TILE"])
        native_crs = str(tile_origins[tile]["native_crs"])
        minimum_x, minimum_y, maximum_x, maximum_y = native_bounds(item.geometry, native_crs)
        origin_x = float(tile_origins[tile]["lambert93_anchor_x"])
        origin_y = float(tile_origins[tile]["lambert93_anchor_y"])
        window = aligned_window(tuple(float(value) for value in item.geometry.bounds), origin_x, origin_y)
        centroid = item.geometry.centroid
        row: dict[str, Any] = {
            "patch_id": patch_id,
            "official_fold": int(item["Fold"]),
            "tile": tile,
            "native_crs": native_crs,
            "native_x_origin": minimum_x,
            "native_y_origin": maximum_y,
            "native_pixel_width": PIXEL_SIZE_METRES,
            "native_pixel_height": -PIXEL_SIZE_METRES,
            "native_width": PATCH_PIXELS,
            "native_height": PATCH_PIXELS,
            "centroid_l93_x": float(centroid.x),
            "centroid_l93_y": float(centroid.y),
            "l93_anchor_x": origin_x,
            "l93_anchor_y": origin_y,
            "l93_column_offset": int(window["column_offset"]),
            "l93_row_offset": int(window["row_offset"]),
            "l93_width": int(window["width"]),
            "l93_height": int(window["height"]),
            "l93_x_origin": float(window["transform_x_origin"]),
            "l93_y_origin": float(window["transform_y_origin"]),
            "l93_pixel_width": PIXEL_SIZE_METRES,
            "l93_pixel_height": -PIXEL_SIZE_METRES,
        }
        for size in sizes:
            column, block_row = block_indices(
                np.asarray([centroid.x]),
                np.asarray([centroid.y]),
                origin_x,
                origin_y,
                size,
            )
            row[f"block_{size}m_column"] = int(column[0])
            row[f"block_{size}m_row"] = int(block_row[0])
            row[f"block_{size}m_id"] = f"{tile}:{size}m:{column[0]}:{block_row[0]}"
        rows.append(row)
    registry = pd.DataFrame.from_records(rows).sort_values("patch_id").reset_index(drop=True)
    diagnostics = block_diagnostics(registry, sizes)

    maximum_dimension_error = max(
        max(value["maximum_native_width_error_metres"], value["maximum_native_height_error_metres"])
        for value in tile_origins.values()
    )
    maximum_phase_error = max(
        max(
            value["maximum_native_x_phase_deviation_metres"],
            value["maximum_native_y_phase_deviation_metres"],
        )
        for value in tile_origins.values()
    )
    errors: list[str] = []
    warnings: list[str] = []
    if maximum_dimension_error > 1e-4:
        errors.append(f"native footprint dimension error {maximum_dimension_error} m exceeds tolerance")
    if maximum_phase_error > 1e-4:
        errors.append(f"native grid phase error {maximum_phase_error} m exceeds tolerance")
    for key, result in diagnostics.items():
        if not result["official_folds_are_group_safe"]:
            warnings.append(
                f"{key}: {result['cross_official_fold_groups']} blocks contain patches from "
                "multiple official folds; do not claim grouped spatial CV with official folds"
            )

    args.output.mkdir(parents=True, exist_ok=True)
    registry_path = args.output / "PATCH_GRID_BLOCK_REGISTRY.csv"
    origins_path = args.output / "TILE_GRID_ORIGINS.json"
    audit_path = args.output / "GRID_BLOCK_REGISTRY_AUDIT.json"
    registry.to_csv(registry_path, index=False, float_format="%.12f")
    write_json(
        origins_path,
        {
            "registry_version": 1,
            "target_crs": LAMBERT93,
            "target_grid_policy": (
                "One 10 m north-up Lambert-93 anchor per native Sentinel-2 tile; each patch "
                "window is snapped outward. Round-trip outputs must return to the exact native "
                "128x128 affine recorded in PATCH_GRID_BLOCK_REGISTRY.csv."
            ),
            "block_policy": (
                "Assign Lambert-93 patch centroids to north-up blocks using the same tile anchor. "
                "Tile is part of every block ID."
            ),
            "tiles": tile_origins,
        },
    )
    registry_audit = {
        "audit_version": 1,
        "status": "verified_with_design_warning" if warnings and not errors else (
            "verified" if not errors else "invalid"
        ),
        "patches": len(registry),
        "tiles": int(registry["tile"].nunique()),
        "official_fold_counts": {
            str(int(key)): int(value)
            for key, value in registry["official_fold"].value_counts().sort_index().items()
        },
        "block_sizes_metres": sizes,
        "block_diagnostics": diagnostics,
        "grid_validation": {
            "maximum_native_dimension_error_metres": maximum_dimension_error,
            "maximum_native_pixel_phase_deviation_metres": maximum_phase_error,
            "tolerance_metres": 1e-4,
            "all_native_footprints_are_1280m_square": maximum_dimension_error <= 1e-4,
            "native_10m_phase_is_constant_within_tile": maximum_phase_error <= 1e-4,
        },
        "authorized_uses": {
            "official_fold_benchmark_cv": True,
            "block_ids_as_held_out_uncertainty_units": True,
            "block_ids_as_grouped_cv_with_official_folds": {
                key: value["official_folds_are_group_safe"]
                for key, value in diagnostics.items()
            },
            "required_for_unsafe_scales": (
                "Create and freeze a separate group-aware spatial-fold assignment before training."
            ),
        },
        "warnings": warnings,
        "errors": errors,
    }
    write_json(audit_path, registry_audit)
    outputs = [registry_path, origins_path, audit_path]
    inputs = [args.config, args.data_audit, args.geometry_decision, args.metadata, Path(__file__)]
    write_json(
        args.output / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed" if not errors else "invalid",
            "python": sys.version,
            "platform": platform.platform(),
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in inputs
            ],
            "artifacts": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in outputs
            ],
        },
    )
    print(json.dumps(registry_audit, indent=2), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

