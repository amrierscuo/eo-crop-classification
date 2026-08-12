"""Consolidate Direction 1 patch shards into a paired dense modelling tensor."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from direction1_feature_extraction import FEATURE_CHANNELS, SENSOR_ORDER
from direction2_core import sha256_file, write_json
from extract_direction1_full_features import GEOMETRY_CONDITIONS, GRID_CONDITIONS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_classification_stage_v3.json"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_features"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "model_matrix"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def validate_sample_pairing(index: pd.DataFrame) -> dict[str, Any]:
    required = {"sample_id", "geometry_condition", "grid_condition", "crop_class", "patch_id"}
    if not required.issubset(index.columns):
        raise ValueError(f"Feature index lacks columns: {sorted(required - set(index.columns))}")
    counts = index.groupby("sample_id").size()
    expected_cells = len(GEOMETRY_CONDITIONS) * len(GRID_CONDITIONS)
    duplicated_cells = index.duplicated(
        ["sample_id", "geometry_condition", "grid_condition"]
    )
    label_counts = index.groupby("sample_id")["crop_class"].nunique()
    patch_counts = index.groupby("sample_id")["patch_id"].nunique()
    return {
        "samples": int(index["sample_id"].nunique()),
        "expected_cells_per_sample": expected_cells,
        "minimum_cells_per_sample": int(counts.min()),
        "maximum_cells_per_sample": int(counts.max()),
        "duplicated_factor_cells": int(duplicated_cells.sum()),
        "samples_with_multiple_labels": int((label_counts != 1).sum()),
        "samples_with_multiple_patch_ids": int((patch_counts != 1).sum()),
        "passed": bool(
            counts.eq(expected_cells).all()
            and not duplicated_cells.any()
            and label_counts.eq(1).all()
            and patch_counts.eq(1).all()
        ),
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    feature_manifest = args.feature_root / "RUN_MANIFEST.json"
    feature_audit_path = args.feature_root / "FULL_FEATURE_AUDIT.json"
    feature_audit = json.loads(feature_audit_path.read_text(encoding="utf-8"))
    if feature_audit.get("status") != "verified":
        raise RuntimeError("Verified full feature audit is required")
    expected_samples = int(config["common_support"]["samples"])
    expected_rows = int(config["common_support"]["expected_feature_rows"])
    months = list(config["monthly_feature_contract"]["months"])
    index = pd.read_csv(args.feature_root / "FEATURE_INDEX.csv")
    index["sample_id"] = index["sample_id"].astype(str)
    index = index.loc[index["eligible_all_factor_conditions"].astype(bool)].copy()
    pairing = validate_sample_pairing(index)
    if not pairing["passed"] or len(index) != expected_rows:
        raise RuntimeError(f"Feature pairing contract failed: {pairing}")
    sample_index = (
        index.drop_duplicates("sample_id")
        .sort_values(["patch_id", "reference_instance_id"])
        [[
            "sample_id",
            "patch_id",
            "reference_instance_id",
            "crop_class",
            "official_fold",
            "spatial_fold_1000m",
            "spatial_fold_2000m",
            "spatial_fold_5000m",
        ]]
        .reset_index(drop=True)
    )
    if len(sample_index) != expected_samples:
        raise RuntimeError(f"Sample index {len(sample_index)} != {expected_samples}")
    sample_position = {
        sample_id: position
        for position, sample_id in enumerate(sample_index["sample_id"])
    }
    geometry_position = {value: position for position, value in enumerate(GEOMETRY_CONDITIONS)}
    grid_position = {value: position for position, value in enumerate(GRID_CONDITIONS)}

    args.output.mkdir(parents=True, exist_ok=True)
    feature_path = args.output / "FEATURES.npy"
    presence_path = args.output / "PRESENCE.npy"
    mask_path = args.output / "MASK_PIXELS.npy"
    temporary_feature = args.output / "FEATURES.part.npy"
    temporary_presence = args.output / "PRESENCE.part.npy"
    temporary_mask = args.output / "MASK_PIXELS.part.npy"
    features = open_memmap(
        temporary_feature,
        mode="w+",
        dtype=np.float32,
        shape=(
            expected_samples,
            len(GEOMETRY_CONDITIONS),
            len(GRID_CONDITIONS),
            len(months),
            len(FEATURE_CHANNELS),
        ),
    )
    presence = open_memmap(
        temporary_presence,
        mode="w+",
        dtype=np.uint8,
        shape=(expected_samples, len(months), len(SENSOR_ORDER)),
    )
    mask_pixels = open_memmap(
        temporary_mask,
        mode="w+",
        dtype=np.int32,
        shape=(expected_samples, len(GEOMETRY_CONDITIONS), len(GRID_CONDITIONS)),
    )
    filled = np.zeros(
        (expected_samples, len(GEOMETRY_CONDITIONS), len(GRID_CONDITIONS)),
        dtype=bool,
    )
    presence_filled = np.zeros(expected_samples, dtype=bool)
    shard_paths = sorted((args.feature_root / "shards").glob("patch_*.npz"))
    for shard_position, shard in enumerate(shard_paths, start=1):
        with np.load(shard, allow_pickle=False) as bundle:
            for row in range(len(bundle["sample_id"])):
                sample_id = str(bundle["sample_id"][row])
                sample = sample_position[sample_id]
                geometry = geometry_position[str(bundle["geometry_condition"][row])]
                grid = grid_position[str(bundle["grid_condition"][row])]
                if filled[sample, geometry, grid]:
                    raise RuntimeError(f"Duplicate dense feature cell: {sample_id}/{geometry}/{grid}")
                features[sample, geometry, grid] = bundle["features"][row]
                mask_pixels[sample, geometry, grid] = int(bundle["mask_pixels"][row])
                filled[sample, geometry, grid] = True
                if not presence_filled[sample]:
                    presence[sample] = bundle["presence"][row]
                    presence_filled[sample] = True
                elif not np.array_equal(presence[sample], bundle["presence"][row]):
                    raise RuntimeError(f"Presence differs across factor cells: {sample_id}")
        if shard_position % 250 == 0 or shard_position == len(shard_paths):
            print(f"CONSOLIDATE {shard_position:04d}/{len(shard_paths):04d}", flush=True)
    if not filled.all() or not presence_filled.all():
        raise RuntimeError("Dense feature matrix has unfilled cells")
    if not np.isfinite(features).all() or np.any(mask_pixels <= 0):
        raise RuntimeError("Dense feature matrix contains non-finite values or vanished masks")
    features.flush()
    presence.flush()
    mask_pixels.flush()
    del features, presence, mask_pixels
    os.replace(temporary_feature, feature_path)
    os.replace(temporary_presence, presence_path)
    os.replace(temporary_mask, mask_path)

    sample_index_path = args.output / "SAMPLE_INDEX.csv"
    audit_path = args.output / "MODEL_MATRIX_AUDIT.json"
    sample_index.to_csv(sample_index_path, index=False)
    audit = {
        "audit_version": 1,
        "status": "verified",
        "samples": len(sample_index),
        "geometry_conditions": GEOMETRY_CONDITIONS,
        "grid_conditions": GRID_CONDITIONS,
        "month_axis": months,
        "feature_channels": FEATURE_CHANNELS,
        "sensor_presence_order": SENSOR_ORDER,
        "features_shape": list(np.load(feature_path, mmap_mode="r").shape),
        "presence_shape": list(np.load(presence_path, mmap_mode="r").shape),
        "mask_pixels_shape": list(np.load(mask_path, mmap_mode="r").shape),
        "pairing": pairing,
        "all_factor_cells_filled": True,
        "presence_identical_across_factor_cells": True,
        "all_features_finite": True,
        "all_masks_nonempty": True,
        "next_path": "run_random_forest_factorial_screen",
        "errors": [],
    }
    write_json(audit_path, audit)
    inputs = [args.config, feature_manifest, feature_audit_path, args.feature_root / "FEATURE_INDEX.csv", Path(__file__)]
    outputs = [feature_path, presence_path, mask_path, sample_index_path, audit_path]
    write_json(
        args.output / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed",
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
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
