"""Smoke-audit monthly common-support feature extraction on all PASTIS-R tiles."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from direction1_feature_extraction import (
    FEATURE_CHANNELS,
    combine_sensor_composites,
    month_axis,
    monthly_composite,
    parcel_monthly_mean,
    roundtrip_categorical_batched,
    roundtrip_continuous_batched,
)
from direction1_grid_roundtrip import roundtrip_categorical, roundtrip_continuous
from direction1_geometry_gate import reference_geometry
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R"
DEFAULT_SUPPORT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "classification_support"
    / "COMMON_CLASSIFICATION_SUPPORT.csv"
)
DEFAULT_REGISTRY = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "grid_block_registry"
    / "PATCH_GRID_BLOCK_REGISTRY.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "notebook_outputs" / "01_direction" / "feature_extraction_audit"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def ordered_dates(properties: dict, key: str) -> list[int]:
    values = properties[key]
    return [int(values[item]) for item in sorted(values, key=lambda item: int(item))]


def main() -> int:
    args = parse_args()
    support = pd.read_csv(args.support)
    registry = pd.read_csv(args.registry)
    metadata = json.loads((DATA / "metadata.geojson").read_text(encoding="utf-8"))
    properties = {
        int(feature["properties"]["ID_PATCH"]): feature["properties"]
        for feature in metadata["features"]
    }
    selected_patches = (
        support[["patch_id", "tile"]]
        .drop_duplicates()
        .sort_values(["tile", "patch_id"])
        .groupby("tile", as_index=False)
        .head(1)
    )
    errors: list[str] = []
    rows = []
    months_seen: set[tuple[str, ...]] = set()
    batch_matches_reference = True
    finite = True
    for _, selected in selected_patches.iterrows():
        patch_id = int(selected["patch_id"])
        grid_row = registry.loc[registry["patch_id"].eq(patch_id)].iloc[0].to_dict()
        props = properties[patch_id]
        dates = {
            "s2": ordered_dates(props, "dates-S2"),
            "s1a": ordered_dates(props, "dates-S1A"),
            "s1d": ordered_dates(props, "dates-S1D"),
        }
        months = month_axis(list(dates.values()))
        months_seen.add(tuple(months))
        composites = {}
        presence = {}
        for sensor, directory, prefix in (
            ("s2", "DATA_S2", "S2"),
            ("s1a", "DATA_S1A", "S1A"),
            ("s1d", "DATA_S1D", "S1D"),
        ):
            array = np.load(DATA / directory / f"{prefix}_{patch_id}.npy", mmap_mode="r")
            composites[sensor], presence[sensor] = monthly_composite(
                array, dates[sensor], months
            )
        feature_cube = combine_sensor_composites(
            composites["s2"], composites["s1a"], composites["s1d"]
        )
        nearest = roundtrip_continuous_batched(
            feature_cube, grid_row, resampling="nearest"
        )
        bilinear = roundtrip_continuous_batched(
            feature_cube, grid_row, resampling="bilinear"
        )
        reference_nearest = roundtrip_continuous(
            feature_cube, grid_row, resampling="nearest"
        )
        reference_bilinear = roundtrip_continuous(
            feature_cube, grid_row, resampling="bilinear"
        )
        batch_matches_reference &= bool(
            np.array_equal(nearest, reference_nearest)
            and np.array_equal(bilinear, reference_bilinear)
        )
        finite &= bool(np.isfinite(nearest).all() and np.isfinite(bilinear).all())

        raw_instance = np.load(DATA / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy")
        semantic = np.load(DATA / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0]
        reference, _ = reference_geometry(raw_instance, semantic)
        categorical_batch = roundtrip_categorical_batched(reference, grid_row)
        categorical_reference = roundtrip_categorical(reference, grid_row)
        batch_matches_reference &= bool(np.array_equal(categorical_batch, categorical_reference))
        sample = support.loc[support["patch_id"].eq(patch_id)].iloc[0]
        for grid_condition, cube, mask_grid in (
            ("native_reference", feature_cube, reference),
            ("lambert93_roundtrip_nearest", nearest, categorical_batch),
            ("lambert93_roundtrip_bilinear", bilinear, categorical_batch),
        ):
            mask = mask_grid == int(sample["oracle_instance_id"])
            values = parcel_monthly_mean(cube, mask)
            rows.append(
                {
                    "patch_id": patch_id,
                    "tile": selected["tile"],
                    "sample_id": sample["sample_id"],
                    "grid_condition": grid_condition,
                    "months": len(months),
                    "channels": len(FEATURE_CHANNELS),
                    "mask_pixels": int(mask.sum()),
                    "finite": bool(np.isfinite(values).all()),
                    "s2_months_present": int(presence["s2"].sum()),
                    "s1a_months_present": int(presence["s1a"].sum()),
                    "s1d_months_present": int(presence["s1d"].sum()),
                }
            )
    if len(months_seen) != 1:
        errors.append(f"selected tiles produce different month axes: {sorted(months_seen)}")
    if not batch_matches_reference:
        errors.append("batched and frozen per-layer round trips differ bitwise")
    if not finite or not all(row["finite"] for row in rows):
        errors.append("feature extraction produced non-finite values")
    if any(row["mask_pixels"] <= 0 for row in rows):
        errors.append("a smoke parcel vanished after grid round trip")

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "FEATURE_EXTRACTION_SMOKE.csv"
    audit_path = args.output / "FEATURE_EXTRACTION_AUDIT.json"
    pd.DataFrame.from_records(rows).to_csv(metrics_path, index=False)
    months = list(next(iter(months_seen))) if len(months_seen) == 1 else []
    audit = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "patches": [int(value) for value in selected_patches["patch_id"]],
        "tiles": [str(value) for value in selected_patches["tile"]],
        "month_axis": months,
        "months": len(months),
        "feature_channels": FEATURE_CHANNELS,
        "batch_matches_frozen_roundtrip_bitwise": batch_matches_reference,
        "all_features_finite": finite,
        "smoke_rows": len(rows),
        "errors": errors,
    }
    write_json(audit_path, audit)
    inputs = [
        args.support,
        args.registry,
        PROJECT_ROOT / "src/direction1_feature_extraction.py",
        PROJECT_ROOT / "src/direction1_grid_roundtrip.py",
        Path(__file__),
    ]
    outputs = [metrics_path, audit_path]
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
    print(json.dumps(audit, indent=2), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

