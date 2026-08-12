"""Build the frozen common-support registry for Direction 1 classification."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from direction1_empirical_fallback import _iou_matrix
from direction1_geometry_gate import reference_geometry
from direction2_core import sha256_file, write_json
from run_direction1_empirical_fallback import crop_class_for_instance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_full_stage_v2.json"
DEFAULT_DATA = PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R"
DEFAULT_GEOMETRY = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_geometry"
DEFAULT_FOLDS = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "spatial_folds"
    / "SPATIAL_FOLD_REGISTRY.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "notebook_outputs" / "01_direction" / "classification_support"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def native(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def match_patch(
    patch_id: int,
    data: Path,
    geometry: Path,
    conditions: list[str],
    frozen: dict[tuple[str, int, int], tuple[bool, float, int, int]],
    match_iou: float,
) -> list[dict[str, Any]]:
    crop_semantic = np.load(data / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0].astype(np.uint8)
    raw_instance = np.load(
        data / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy"
    ).astype(np.int32)
    reference, geometry_code = reference_geometry(raw_instance, crop_semantic)
    valid = geometry_code != 3
    reference_ids = np.unique(reference)
    reference_ids = reference_ids[reference_ids > 0].astype(np.int64)
    classes = {
        int(identifier): crop_class_for_instance(
            reference, crop_semantic, int(identifier)
        )
        for identifier in reference_ids
    }
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        predicted = np.load(
            geometry / "predictions" / condition / f"{patch_id}_instances.npz"
        )["instances"].astype(np.int32)
        predicted[~valid] = 0
        predicted_ids = np.unique(predicted)
        predicted_ids = predicted_ids[predicted_ids > 0].astype(np.int64)
        matrix, reference_areas, _ = _iou_matrix(
            reference, predicted, reference_ids, predicted_ids
        )
        assignments: dict[int, tuple[int, float]] = {}
        if matrix.size:
            row_indices, column_indices = linear_sum_assignment(-matrix)
            assignments = {
                int(reference_ids[row_index]): (
                    int(predicted_ids[column_index]),
                    float(matrix[row_index, column_index]),
                )
                for row_index, column_index in zip(
                    row_indices, column_indices, strict=True
                )
            }
        for reference_id_raw in reference_ids:
            reference_id = int(reference_id_raw)
            candidate_id, candidate_iou = assignments.get(reference_id, (0, 0.0))
            matched = bool(candidate_id > 0 and candidate_iou >= match_iou)
            frozen_key = (condition, patch_id, reference_id)
            if frozen_key not in frozen:
                raise RuntimeError(f"Frozen match row is missing: {frozen_key}")
            frozen_matched, frozen_iou, frozen_area, frozen_class = frozen[frozen_key]
            if matched != frozen_matched:
                raise RuntimeError(f"Match decision differs from frozen geometry: {frozen_key}")
            if int(reference_areas[reference_id]) != frozen_area or classes[reference_id] != frozen_class:
                raise RuntimeError(f"Reference attributes differ from frozen geometry: {frozen_key}")
            if matched and abs(candidate_iou - frozen_iou) > 1e-12:
                raise RuntimeError(f"Matched IoU differs from frozen geometry: {frozen_key}")
            rows.append(
                {
                    "condition": condition,
                    "patch_id": patch_id,
                    "reference_instance_id": reference_id,
                    "reference_area_pixels": int(reference_areas[reference_id]),
                    "crop_class": int(classes[reference_id]),
                    "candidate_predicted_instance_id": candidate_id,
                    "candidate_assigned_iou": candidate_iou,
                    "matched_predicted_instance_id": candidate_id if matched else 0,
                    "matched": matched,
                }
            )
    return rows


def common_support(
    mapping: pd.DataFrame,
    folds: pd.DataFrame,
    conditions: list[str],
) -> pd.DataFrame:
    keys = ["patch_id", "reference_instance_id"]
    matched = mapping.pivot(index=keys, columns="condition", values="matched")
    common_index = matched.index[matched[conditions].astype(bool).all(axis=1)]
    base = (
        mapping.drop_duplicates(keys)
        .set_index(keys)[["reference_area_pixels", "crop_class"]]
        .loc[common_index]
        .reset_index()
    )
    base.insert(
        0,
        "sample_id",
        [
            f"{int(patch_id)}:{int(reference_id)}"
            for patch_id, reference_id in zip(
                base["patch_id"], base["reference_instance_id"], strict=True
            )
        ],
    )
    base["oracle_instance_id"] = base["reference_instance_id"].astype(int)
    for condition in conditions:
        subset = mapping.loc[mapping["condition"].eq(condition)].set_index(keys)
        base[f"predicted_instance_id__{condition}"] = [
            int(subset.loc[index, "matched_predicted_instance_id"])
            for index in common_index
        ]
        base[f"matched_iou__{condition}"] = [
            float(subset.loc[index, "candidate_assigned_iou"])
            for index in common_index
        ]
    return base.merge(folds, on="patch_id", how="left", validate="many_to_one")


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    conditions = [
        value for value in config["factors"]["geometry"] if value != "oracle_reference_instances"
    ]
    expected_common = int(
        config["classification_support"]["expected_common_reference_parcels"]
    )
    match_iou = 0.5
    folds = pd.read_csv(args.folds)
    frozen_path = args.geometry / "FULL_INSTANCE_MATCHES.csv"
    frozen_frame = pd.read_csv(
        frozen_path,
        usecols=[
            "condition",
            "patch_id",
            "reference_instance_id",
            "reference_area_pixels",
            "crop_class",
            "assigned_iou",
            "matched",
        ],
    )
    frozen = {
        (str(row.condition), int(row.patch_id), int(row.reference_instance_id)): (
            bool(row.matched),
            float(row.assigned_iou),
            int(row.reference_area_pixels),
            int(row.crop_class),
        )
        for row in frozen_frame.itertuples(index=False)
    }
    input_fingerprints = {
        "config_sha256": sha256_file(args.config),
        "geometry_manifest_sha256": sha256_file(args.geometry / "RUN_MANIFEST.json"),
        "frozen_matches_sha256": sha256_file(frozen_path),
        "fold_registry_sha256": sha256_file(args.folds),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    checkpoint_dir = args.output / "_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    resumed = 0
    computed = 0
    patch_ids = sorted(int(value) for value in folds["patch_id"].unique())
    for position, patch_id in enumerate(patch_ids, start=1):
        checkpoint = checkpoint_dir / f"{position:04d}_{patch_id}.json"
        payload: dict[str, Any] | None = None
        if checkpoint.is_file():
            candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
            if (
                candidate.get("checkpoint_version") == 1
                and int(candidate.get("patch_id", -1)) == patch_id
                and candidate.get("input_fingerprints") == input_fingerprints
            ):
                payload = candidate
                resumed += 1
        if payload is None:
            rows = match_patch(
                patch_id,
                args.data,
                args.geometry,
                conditions,
                frozen,
                match_iou,
            )
            payload = {
                "checkpoint_version": 1,
                "patch_id": patch_id,
                "input_fingerprints": input_fingerprints,
                "rows": [{key: native(value) for key, value in row.items()} for row in rows],
            }
            temporary = checkpoint.with_suffix(".json.part")
            write_json(temporary, payload)
            temporary.replace(checkpoint)
            computed += 1
        all_rows.extend(payload["rows"])
        if position % 25 == 0 or position == len(patch_ids):
            write_json(
                args.output / "RUN_PROGRESS.json",
                {
                    "status": "in_progress" if position < len(patch_ids) else "patches_complete",
                    "patches_complete": position,
                    "patches_total": len(patch_ids),
                    "resumed_patches": resumed,
                    "computed_patches": computed,
                    "input_fingerprints": input_fingerprints,
                },
            )
            print(
                f"SUPPORT {position:04d}/{len(patch_ids):04d} "
                f"resumed={resumed} computed={computed}",
                flush=True,
            )

    mapping = pd.DataFrame.from_records(all_rows).sort_values(
        ["condition", "patch_id", "reference_instance_id"]
    )
    if len(mapping) != len(frozen_frame):
        raise RuntimeError(f"Mapping rows {len(mapping)} != frozen rows {len(frozen_frame)}")
    support = common_support(mapping, folds, conditions)
    if len(support) != expected_common:
        raise RuntimeError(f"Common support {len(support)} != expected {expected_common}")
    if set(support["crop_class"]) != set(range(1, 19)):
        raise RuntimeError("Common classification support does not contain all 18 crop classes")

    mapping_path = args.output / "ALL_REFERENCE_MATCH_MAPPING.csv"
    support_path = args.output / "COMMON_CLASSIFICATION_SUPPORT.csv"
    audit_path = args.output / "CLASSIFICATION_SUPPORT_AUDIT.json"
    mapping.to_csv(mapping_path, index=False, float_format="%.15g")
    support.to_csv(support_path, index=False, float_format="%.15g")
    fold_columns = [
        "official_fold",
        "spatial_fold_1000m",
        "spatial_fold_2000m",
        "spatial_fold_5000m",
    ]
    audit = {
        "audit_version": 1,
        "status": "verified",
        "match_iou": match_iou,
        "conditions": conditions,
        "reference_mapping_rows": len(mapping),
        "common_reference_parcels": len(support),
        "crop_class_counts": {
            str(int(key)): int(value)
            for key, value in support["crop_class"].value_counts().sort_index().items()
        },
        "patches_with_common_support": int(support["patch_id"].nunique()),
        "fold_counts": {
            column: {
                str(int(key)): int(value)
                for key, value in support[column].value_counts().sort_index().items()
            }
            for column in fold_columns
        },
        "minimum_class_count_per_fold": {
            column: int(pd.crosstab(support["crop_class"], support[column]).min().min())
            for column in fold_columns
        },
        "label_policy": config["classification_support"],
        "cross_check": "Every matched flag and every accepted IoU equals the frozen geometry run.",
        "next_path": "extract_monthly_multiview_features_on_common_support",
        "errors": [],
    }
    write_json(audit_path, audit)
    progress = json.loads((args.output / "RUN_PROGRESS.json").read_text(encoding="utf-8"))
    progress.update(status="completed", common_reference_parcels=len(support))
    write_json(args.output / "RUN_PROGRESS.json", progress)
    compact_outputs = [mapping_path, support_path, audit_path]
    checkpoint_outputs = sorted(checkpoint_dir.glob("*.json"))
    inputs = [
        args.config,
        args.geometry / "RUN_MANIFEST.json",
        frozen_path,
        args.folds,
        Path(__file__),
    ]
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
                for path in compact_outputs + checkpoint_outputs
            ],
        },
    )
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
