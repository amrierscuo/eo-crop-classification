"""Extract checkpointed monthly multiview features for the full Direction 1 support."""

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

from direction1_feature_extraction import (
    FEATURE_CHANNELS,
    SENSOR_ORDER,
    combine_sensor_composites,
    monthly_composite,
    parcel_monthly_mean,
    roundtrip_categorical_batched,
    roundtrip_continuous_batched,
)
from direction1_geometry_gate import reference_geometry
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_classification_stage_v3.json"
DEFAULT_DATA = PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R"
DEFAULT_GEOMETRY = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_geometry"
DEFAULT_GRID = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "grid_block_registry"
    / "PATCH_GRID_BLOCK_REGISTRY.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_features"


GEOMETRY_CONDITIONS = [
    "oracle_reference_instances",
    "empirical_rwanda_teacher",
    "empirical_rwanda_single_date",
    "empirical_rwanda_two_date",
]
GRID_CONDITIONS = [
    "native_reference",
    "lambert93_roundtrip_nearest",
    "lambert93_roundtrip_bilinear",
]
FOLD_COLUMNS = [
    "official_fold",
    "spatial_fold_1000m",
    "spatial_fold_2000m",
    "spatial_fold_5000m",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def ordered_dates(properties: dict[str, Any], key: str) -> list[int]:
    values = properties[key]
    return [int(values[item]) for item in sorted(values, key=lambda item: int(item))]


def verify_contract(config: dict[str, Any]) -> list[Path]:
    contracts = [
        config["base_full_stage"],
        {
            "path": config["common_support"]["audit"],
            "sha256": config["common_support"]["audit_sha256"],
        },
        {
            "path": config["common_support"]["manifest"],
            "sha256": config["common_support"]["manifest_sha256"],
        },
        {
            "path": config["feature_extractor_audit"]["path"],
            "sha256": config["feature_extractor_audit"]["sha256"],
        },
        {
            "path": config["feature_extractor_audit"]["manifest"],
            "sha256": config["feature_extractor_audit"]["manifest_sha256"],
        },
        config["grid_registry_manifest"],
    ]
    paths = []
    for contract in contracts:
        path = PROJECT_ROOT / contract["path"]
        if not path.is_file() or sha256_file(path) != contract["sha256"]:
            raise RuntimeError(f"Classification-stage artifact contract failed: {path}")
        paths.append(path)
    return paths


def process_patch(
    patch_id: int,
    samples: pd.DataFrame,
    grid_row: dict[str, Any],
    properties: dict[str, Any],
    months: list[str],
    data: Path,
    geometry_root: Path,
) -> dict[str, np.ndarray]:
    composites: dict[str, np.ndarray] = {}
    presence: dict[str, np.ndarray] = {}
    for sensor, directory, prefix, date_key in (
        ("s2", "DATA_S2", "S2", "dates-S2"),
        ("s1a", "DATA_S1A", "S1A", "dates-S1A"),
        ("s1d", "DATA_S1D", "S1D", "dates-S1D"),
    ):
        array = np.load(data / directory / f"{prefix}_{patch_id}.npy", mmap_mode="r")
        composites[sensor], presence[sensor] = monthly_composite(
            array, ordered_dates(properties, date_key), months
        )
    native_features = combine_sensor_composites(
        composites["s2"], composites["s1a"], composites["s1d"]
    )
    feature_grids = {
        "native_reference": native_features,
        "lambert93_roundtrip_nearest": roundtrip_continuous_batched(
            native_features, grid_row, resampling="nearest"
        ),
        "lambert93_roundtrip_bilinear": roundtrip_continuous_batched(
            native_features, grid_row, resampling="bilinear"
        ),
    }
    semantic = np.load(data / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0]
    raw_instance = np.load(data / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy")
    reference, _ = reference_geometry(raw_instance, semantic)
    masks = [reference]
    for condition in GEOMETRY_CONDITIONS[1:]:
        masks.append(
            np.load(
                geometry_root
                / "predictions"
                / condition
                / f"{patch_id}_instances.npz"
            )["instances"]
        )
    native_masks = np.stack(masks).astype(np.int32, copy=False)
    roundtrip_masks = roundtrip_categorical_batched(native_masks, grid_row)
    mask_grids = {
        "native_reference": native_masks,
        "lambert93_roundtrip_nearest": roundtrip_masks,
        "lambert93_roundtrip_bilinear": roundtrip_masks,
    }
    presence_matrix = np.stack([presence[sensor] for sensor in SENSOR_ORDER], axis=1)

    feature_rows: list[np.ndarray] = []
    presence_rows: list[np.ndarray] = []
    mask_pixels: list[int] = []
    sample_ids: list[str] = []
    reference_ids: list[int] = []
    crop_classes: list[int] = []
    geometry_names: list[str] = []
    grid_names: list[str] = []
    folds: dict[str, list[int]] = {column: [] for column in FOLD_COLUMNS}
    for sample in samples.itertuples(index=False):
        identifiers = {
            "oracle_reference_instances": int(sample.oracle_instance_id),
            "empirical_rwanda_teacher": int(
                getattr(sample, "predicted_instance_id__empirical_rwanda_teacher")
            ),
            "empirical_rwanda_single_date": int(
                getattr(sample, "predicted_instance_id__empirical_rwanda_single_date")
            ),
            "empirical_rwanda_two_date": int(
                getattr(sample, "predicted_instance_id__empirical_rwanda_two_date")
            ),
        }
        for geometry_index, geometry_condition in enumerate(GEOMETRY_CONDITIONS):
            identifier = identifiers[geometry_condition]
            for grid_condition in GRID_CONDITIONS:
                mask = mask_grids[grid_condition][geometry_index] == identifier
                feature_rows.append(
                    parcel_monthly_mean(feature_grids[grid_condition], mask)
                )
                presence_rows.append(presence_matrix)
                mask_pixels.append(int(mask.sum()))
                sample_ids.append(str(sample.sample_id))
                reference_ids.append(int(sample.reference_instance_id))
                crop_classes.append(int(sample.crop_class))
                geometry_names.append(geometry_condition)
                grid_names.append(grid_condition)
                for column in FOLD_COLUMNS:
                    folds[column].append(int(getattr(sample, column)))
    return {
        "features": np.stack(feature_rows).astype(np.float32, copy=False),
        "presence": np.stack(presence_rows).astype(np.uint8, copy=False),
        "mask_pixels": np.asarray(mask_pixels, dtype=np.int32),
        "sample_id": np.asarray(sample_ids, dtype=str),
        "patch_id": np.full(len(feature_rows), patch_id, dtype=np.int32),
        "reference_instance_id": np.asarray(reference_ids, dtype=np.int32),
        "crop_class": np.asarray(crop_classes, dtype=np.int16),
        "geometry_condition": np.asarray(geometry_names, dtype=str),
        "grid_condition": np.asarray(grid_names, dtype=str),
        **{column: np.asarray(values, dtype=np.int16) for column, values in folds.items()},
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    contract_inputs = verify_contract(config)
    months = list(config["monthly_feature_contract"]["months"])
    if list(config["monthly_feature_contract"]["channels"]) != FEATURE_CHANNELS:
        raise RuntimeError("Feature channel contract differs from implementation")
    support_path = PROJECT_ROOT / config["common_support"]["path"]
    support = pd.read_csv(support_path)
    expected_samples = int(config["common_support"]["samples"])
    expected_rows = int(config["common_support"]["expected_feature_rows"])
    if len(support) != expected_samples:
        raise RuntimeError(f"Common support {len(support)} != {expected_samples}")
    grid = pd.read_csv(args.grid).set_index("patch_id")
    metadata = json.loads((args.data / "metadata.geojson").read_text(encoding="utf-8"))
    properties = {
        int(feature["properties"]["ID_PATCH"]): feature["properties"]
        for feature in metadata["features"]
    }
    input_fingerprints = {
        "config_sha256": sha256_file(args.config),
        "support_manifest_sha256": config["common_support"]["manifest_sha256"],
        "grid_manifest_sha256": config["grid_registry_manifest"]["sha256"],
        "feature_core_sha256": sha256_file(
            PROJECT_ROOT / "src" / "direction1_feature_extraction.py"
        ),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    shard_dir = args.output / "shards"
    checkpoint_dir = args.output / "_checkpoints"
    shard_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    patch_ids = sorted(int(value) for value in support["patch_id"].unique())
    resumed = 0
    computed = 0
    for position, patch_id in enumerate(patch_ids, start=1):
        shard = shard_dir / f"patch_{patch_id}.npz"
        checkpoint = checkpoint_dir / f"{position:04d}_{patch_id}.json"
        valid_checkpoint = False
        if checkpoint.is_file() and shard.is_file():
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            valid_checkpoint = bool(
                payload.get("checkpoint_version") == 1
                and int(payload.get("patch_id", -1)) == patch_id
                and payload.get("input_fingerprints") == input_fingerprints
                and int(payload.get("shard_bytes", -1)) == shard.stat().st_size
                and payload.get("shard_sha256") == sha256_file(shard)
            )
        if valid_checkpoint:
            resumed += 1
        else:
            patch_samples = support.loc[support["patch_id"].eq(patch_id)].copy()
            arrays = process_patch(
                patch_id,
                patch_samples,
                grid.loc[patch_id].to_dict(),
                properties[patch_id],
                months,
                args.data,
                args.geometry,
            )
            expected_patch_rows = len(patch_samples) * len(GEOMETRY_CONDITIONS) * len(GRID_CONDITIONS)
            if len(arrays["features"]) != expected_patch_rows:
                raise RuntimeError(f"Patch {patch_id} feature row count is incomplete")
            finite_rows = np.isfinite(arrays["features"]).all(axis=(1, 2))
            if not np.array_equal(finite_rows, arrays["mask_pixels"] > 0):
                raise RuntimeError(f"Patch {patch_id} has non-finite non-empty parcel features")
            temporary = shard.with_suffix(".part.npz")
            np.savez_compressed(temporary, **arrays)
            os.replace(temporary, shard)
            payload = {
                "checkpoint_version": 1,
                "patch_id": patch_id,
                "samples": len(patch_samples),
                "feature_rows": expected_patch_rows,
                "vanished_mask_rows": int((arrays["mask_pixels"] == 0).sum()),
                "shard_path": portable(shard),
                "shard_bytes": shard.stat().st_size,
                "shard_sha256": sha256_file(shard),
                "input_fingerprints": input_fingerprints,
            }
            temporary_checkpoint = checkpoint.with_suffix(".json.part")
            write_json(temporary_checkpoint, payload)
            os.replace(temporary_checkpoint, checkpoint)
            computed += 1
        if position % 25 == 0 or position == len(patch_ids):
            write_json(
                args.output / "RUN_PROGRESS.json",
                {
                    "status": "in_progress" if position < len(patch_ids) else "shards_complete",
                    "patches_complete": position,
                    "patches_total": len(patch_ids),
                    "resumed_patches": resumed,
                    "computed_patches": computed,
                    "input_fingerprints": input_fingerprints,
                },
            )
            print(
                f"FEATURES {position:04d}/{len(patch_ids):04d} "
                f"resumed={resumed} computed={computed}",
                flush=True,
            )

    index_rows: list[dict[str, Any]] = []
    for shard in sorted(shard_dir.glob("patch_*.npz")):
        with np.load(shard, allow_pickle=False) as bundle:
            row_count = len(bundle["sample_id"])
            finite = np.isfinite(bundle["features"]).all(axis=(1, 2))
            for row_index in range(row_count):
                index_rows.append(
                    {
                        "shard": portable(shard),
                        "shard_row": row_index,
                        "sample_id": str(bundle["sample_id"][row_index]),
                        "patch_id": int(bundle["patch_id"][row_index]),
                        "reference_instance_id": int(bundle["reference_instance_id"][row_index]),
                        "crop_class": int(bundle["crop_class"][row_index]),
                        "geometry_condition": str(bundle["geometry_condition"][row_index]),
                        "grid_condition": str(bundle["grid_condition"][row_index]),
                        "mask_pixels": int(bundle["mask_pixels"][row_index]),
                        "finite": bool(finite[row_index]),
                        **{
                            column: int(bundle[column][row_index])
                            for column in FOLD_COLUMNS
                        },
                    }
                )
    feature_index = pd.DataFrame.from_records(index_rows)
    if len(feature_index) != expected_rows:
        raise RuntimeError(f"Feature rows {len(feature_index)} != {expected_rows}")
    cell_count = len(GEOMETRY_CONDITIONS) * len(GRID_CONDITIONS)
    eligibility = feature_index.groupby("sample_id").agg(
        feature_rows=("sample_id", "size"),
        all_masks_present=("mask_pixels", lambda values: bool((values > 0).all())),
        all_features_finite=("finite", "all"),
    )
    eligible_ids = set(
        eligibility.index[
            eligibility["feature_rows"].eq(cell_count)
            & eligibility["all_masks_present"]
            & eligibility["all_features_finite"]
        ]
    )
    final_support = support.loc[support["sample_id"].astype(str).isin(eligible_ids)].copy()
    feature_index["eligible_all_factor_conditions"] = feature_index["sample_id"].isin(eligible_ids)
    index_path = args.output / "FEATURE_INDEX.csv"
    final_support_path = args.output / "FINAL_FACTORIAL_SUPPORT.csv"
    audit_path = args.output / "FULL_FEATURE_AUDIT.json"
    feature_index.to_csv(index_path, index=False)
    final_support.to_csv(final_support_path, index=False)
    vanished = (
        feature_index.loc[feature_index["mask_pixels"].eq(0)]
        .groupby(["geometry_condition", "grid_condition"])
        .size()
    )
    audit = {
        "audit_version": 1,
        "status": "verified",
        "month_axis": months,
        "feature_channels": FEATURE_CHANNELS,
        "sensor_presence_order": SENSOR_ORDER,
        "patch_shards": len(patch_ids),
        "input_common_samples": len(support),
        "feature_rows": len(feature_index),
        "expected_cells_per_sample": cell_count,
        "final_factorial_samples": len(final_support),
        "samples_excluded_after_grid_roundtrip": len(support) - len(final_support),
        "vanished_mask_rows": int(feature_index["mask_pixels"].eq(0).sum()),
        "vanished_mask_rows_by_condition": {
            f"{geometry}/{grid_condition}": int(value)
            for (geometry, grid_condition), value in vanished.items()
        },
        "final_crop_class_counts": {
            str(int(key)): int(value)
            for key, value in final_support["crop_class"].value_counts().sort_index().items()
        },
        "minimum_final_class_count_per_fold": {
            column: int(
                pd.crosstab(final_support["crop_class"], final_support[column]).min().min()
            )
            for column in FOLD_COLUMNS
        },
        "next_path": "run_random_forest_factorial_screen",
        "errors": [],
    }
    write_json(audit_path, audit)
    progress = json.loads((args.output / "RUN_PROGRESS.json").read_text(encoding="utf-8"))
    progress.update(status="completed", final_factorial_samples=len(final_support))
    write_json(args.output / "RUN_PROGRESS.json", progress)
    compact_outputs = [index_path, final_support_path, audit_path]
    shard_outputs = sorted(shard_dir.glob("*.npz"))
    input_paths = [args.config, support_path, args.grid, Path(__file__), *contract_inputs]
    write_json(
        args.output / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed",
            "python": sys.version,
            "platform": platform.platform(),
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in input_paths
            ],
            "artifacts": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in compact_outputs + shard_outputs
            ],
        },
    )
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
