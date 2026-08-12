"""Freeze leak-free stratified spatial folds for Direction 1 at 1/2/5 km."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from direction1_grid_registry import stratified_group_folds
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_GRID_REGISTRY = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "grid_block_registry"
    / "PATCH_GRID_BLOCK_REGISTRY.csv"
)
DEFAULT_GRID_AUDIT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "grid_block_registry"
    / "GRID_BLOCK_REGISTRY_AUDIT.json"
)
DEFAULT_MATCHES = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_geometry"
    / "FULL_INSTANCE_MATCHES.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "spatial_folds"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--grid-registry", type=Path, default=DEFAULT_GRID_REGISTRY)
    parser.add_argument("--grid-audit", type=Path, default=DEFAULT_GRID_AUDIT)
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def assignment_audit(
    observations: pd.DataFrame,
    patches: pd.DataFrame,
    size: int,
    fold_count: int,
) -> dict[str, Any]:
    group_column = f"block_{size}m_id"
    fold_column = f"spatial_fold_{size}m"
    group_fold_counts = patches.groupby(group_column)[fold_column].nunique()
    patch_counts = patches[fold_column].value_counts().reindex(range(1, fold_count + 1), fill_value=0)
    joined = observations.merge(
        patches[["patch_id", fold_column]], on="patch_id", how="left", validate="many_to_one"
    )
    parcel_counts = joined[fold_column].value_counts().reindex(range(1, fold_count + 1), fill_value=0)
    class_fold = pd.crosstab(joined["crop_class"], joined[fold_column]).reindex(
        index=range(1, 19), columns=range(1, fold_count + 1), fill_value=0
    )
    expected = class_fold.sum(axis=1).to_numpy(dtype=float)[:, None] / fold_count
    relative = np.abs(class_fold.to_numpy(dtype=float) - expected) / np.maximum(expected, 1.0)
    overlap = pd.crosstab(patches["official_fold"], patches[fold_column]).reindex(
        index=range(1, fold_count + 1), columns=range(1, fold_count + 1), fill_value=0
    )
    return {
        "block_size_metres": size,
        "groups": int(patches[group_column].nunique()),
        "groups_assigned_to_multiple_folds": int((group_fold_counts > 1).sum()),
        "patch_counts_by_fold": {str(key): int(value) for key, value in patch_counts.items()},
        "reference_parcel_counts_by_fold": {
            str(key): int(value) for key, value in parcel_counts.items()
        },
        "minimum_class_count_in_any_fold": int(class_fold.min().min()),
        "maximum_class_relative_deviation_from_equal_share": float(relative.max()),
        "class_counts_by_fold": {
            str(int(label)): {str(int(fold)): int(class_fold.loc[label, fold]) for fold in class_fold.columns}
            for label in class_fold.index
        },
        "official_vs_spatial_fold_patch_counts": {
            str(int(official)): {
                str(int(spatial)): int(overlap.loc[official, spatial])
                for spatial in overlap.columns
            }
            for official in overlap.index
        },
    }


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    grid_audit = load_json(args.grid_audit)
    if grid_audit.get("status") not in {"verified", "verified_with_design_warning"}:
        raise RuntimeError("Verified grid/block registry is required")
    seed = int(config["seed"])
    fold_count = int(config["frozen_protocol"]["official_folds"])
    sizes = [int(value) for value in grid_audit["block_sizes_metres"]]
    patches = pd.read_csv(args.grid_registry)
    matches = pd.read_csv(
        args.matches,
        usecols=["condition", "patch_id", "reference_instance_id", "crop_class"],
    )
    condition_count = int(matches["condition"].nunique())
    consistency = matches.groupby(["patch_id", "reference_instance_id"]).agg(
        conditions=("condition", "nunique"),
        crop_classes=("crop_class", "nunique"),
        crop_class=("crop_class", "first"),
    )
    if condition_count != 3 or not consistency["conditions"].eq(condition_count).all():
        raise RuntimeError("Reference parcel support is not identical across geometry conditions")
    if not consistency["crop_classes"].eq(1).all() or consistency["crop_class"].isna().any():
        raise RuntimeError("Reference crop labels differ across geometry conditions")
    observations = consistency.reset_index()[
        ["patch_id", "reference_instance_id", "crop_class"]
    ].copy()
    observations["crop_class"] = observations["crop_class"].astype(int)
    if set(observations["crop_class"].unique()) != set(range(1, 19)):
        raise RuntimeError("All 18 PASTIS crop classes are required for stratification")
    if set(observations["patch_id"]) != set(patches["patch_id"]):
        raise RuntimeError("Every patch must have reference parcels before spatial splitting")

    result = patches[["patch_id", "official_fold", "tile"]].copy()
    audits: dict[str, Any] = {}
    for size_index, size in enumerate(sizes):
        group_column = f"block_{size}m_id"
        patch_groups = patches[["patch_id", group_column]].copy()
        split_rows = observations.merge(
            patch_groups, on="patch_id", how="left", validate="many_to_one"
        ).sort_values(["patch_id", "reference_instance_id"])
        group_to_fold = stratified_group_folds(
            split_rows["crop_class"].to_numpy(),
            split_rows[group_column].to_numpy(),
            seed=seed + size_index * 1009 + size,
            fold_count=fold_count,
        )
        fold_column = f"spatial_fold_{size}m"
        result[group_column] = patches[group_column]
        result[fold_column] = patches[group_column].map(group_to_fold).astype(int)
        audits[f"{size}m"] = assignment_audit(
            observations, result, size, fold_count
        )
        if audits[f"{size}m"]["groups_assigned_to_multiple_folds"]:
            raise RuntimeError(f"{size} m assignment leaks spatial groups")

    args.output.mkdir(parents=True, exist_ok=True)
    registry_path = args.output / "SPATIAL_FOLD_REGISTRY.csv"
    audit_path = args.output / "SPATIAL_FOLD_AUDIT.json"
    result.sort_values("patch_id").to_csv(registry_path, index=False)
    audit = {
        "audit_version": 1,
        "status": "verified",
        "seed_base": seed,
        "fold_count": fold_count,
        "patches": int(len(result)),
        "reference_parcels_used_for_stratification": int(len(observations)),
        "crop_classes": sorted(int(value) for value in observations["crop_class"].unique()),
        "split_regimes": {
            "official": (
                "Use released official folds for benchmark comparability; these remain unchanged."
            ),
            "spatial": (
                "Use spatial_fold_<size>m for transferability experiments. Each size has its own "
                "five-fold group-aware assignment and every patch is held out exactly once."
            ),
        },
        "stratification_policy": (
            "StratifiedGroupKFold on reference parcel crop classes; group is the frozen patch-centroid "
            "block. Predicted geometry, match status, IoU and downstream model outcomes are forbidden."
        ),
        "pairing_policy": (
            "All geometry/grid/view conditions reuse the same registry at a given scale. Comparisons "
            "within a scale are paired; effects across block scales must be labelled sensitivity analyses."
        ),
        "assignments": audits,
        "errors": [],
    }
    write_json(audit_path, audit)
    outputs = [registry_path, audit_path]
    inputs = [args.config, args.grid_registry, args.grid_audit, args.matches, Path(__file__)]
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

