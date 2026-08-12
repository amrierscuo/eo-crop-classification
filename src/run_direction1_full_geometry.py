"""Apply the authorized Rwanda-calibrated geometry models to full PASTIS-R."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from direction2_core import sha256_file, write_json
from run_direction1_empirical_fallback import (
    OUTPUT_CONDITIONS,
    PROJECT_ROOT,
    SOURCE_CONDITIONS,
    apply_to_pastis,
    load_pastis_records,
    pastis_area_edges,
    pastis_summary,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R"
DEFAULT_DATA_AUDIT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_download"
    / "PASTIS_R_DATA_AUDIT.json"
)
DEFAULT_MODELS = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "empirical_fallback"
    / "full"
    / "RWANDA_EMPIRICAL_MODELS.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_geometry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--data-audit", type=Path, default=DEFAULT_DATA_AUDIT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def common_support(matches: pd.DataFrame) -> dict[str, Any]:
    matched_sets: dict[str, set[tuple[int, int]]] = {}
    for condition in OUTPUT_CONDITIONS.values():
        subset = matches.loc[
            matches["condition"].eq(condition) & matches["matched"].astype(bool)
        ]
        matched_sets[condition] = set(
            zip(subset["patch_id"].astype(int), subset["reference_instance_id"].astype(int))
        )
    common = set.intersection(*(matched_sets[condition] for condition in OUTPUT_CONDITIONS.values()))
    first_condition = next(iter(OUTPUT_CONDITIONS.values()))
    first = matches.loc[matches["condition"].eq(first_condition)].copy()
    first["key"] = list(
        zip(first["patch_id"].astype(int), first["reference_instance_id"].astype(int))
    )
    selected = first.loc[first["key"].isin(common)]
    fold_counts = selected.groupby("fold").size().reindex(range(1, 6), fill_value=0)
    class_counts = selected.groupby("crop_class").size().sort_index()
    return {
        "common_matched_reference_parcels": int(len(common)),
        "fold_counts": {str(int(key)): int(value) for key, value in fold_counts.items()},
        "crop_class_counts": {str(int(key)): int(value) for key, value in class_counts.items()},
        "crop_classes_with_at_least_ten": int((class_counts >= 10).sum()),
    }


def manifest(inputs: list[Path], outputs: list[Path]) -> dict[str, Any]:
    return {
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
    }


def frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a frame to JSON-native records with stable numeric precision."""
    return json.loads(frame.to_json(orient="records", double_precision=15))


def apply_to_pastis_checkpointed(
    records: list[dict[str, Any]],
    models: dict[str, dict[str, Any]],
    target_edges: list[float],
    output: Path,
    input_fingerprints: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply geometry one patch at a time and retain restart-safe evidence.

    A complete patch checkpoint is written only after its three prediction
    rasters and all associated rows have been produced.  Checkpoints are bound
    to the exact config, audit, model and runner hashes, so stale results cannot
    silently enter a resumed run.
    """
    checkpoint_dir = output / "_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    resumed = 0
    computed = 0

    for position, record in enumerate(records, start=1):
        patch_id = int(record["patch_id"])
        checkpoint = checkpoint_dir / f"{position:04d}_{patch_id}.json"
        expected_predictions = [
            output / "predictions" / condition / f"{patch_id}_instances.npz"
            for condition in OUTPUT_CONDITIONS.values()
        ]
        payload: dict[str, Any] | None = None
        if checkpoint.is_file() and all(path.is_file() for path in expected_predictions):
            candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
            if (
                candidate.get("checkpoint_version") == 1
                and int(candidate.get("patch_id", -1)) == patch_id
                and candidate.get("input_fingerprints") == input_fingerprints
                and len(candidate.get("metrics", [])) == len(OUTPUT_CONDITIONS)
                and len(candidate.get("generations", [])) == len(OUTPUT_CONDITIONS)
            ):
                payload = candidate
                resumed += 1

        if payload is None:
            metrics, matches, generations = apply_to_pastis(
                [record], models, target_edges, output
            )
            payload = {
                "checkpoint_version": 1,
                "patch_id": patch_id,
                "position": position,
                "input_fingerprints": input_fingerprints,
                "metrics": frame_records(metrics),
                "matches": frame_records(matches),
                "generations": frame_records(generations),
            }
            temporary = checkpoint.with_suffix(".json.part")
            write_json(temporary, payload)
            temporary.replace(checkpoint)
            computed += 1

        metric_rows.extend(payload["metrics"])
        match_rows.extend(payload["matches"])
        generation_rows.extend(payload["generations"])
        if position % 25 == 0 or position == len(records):
            write_json(
                output / "RUN_PROGRESS.json",
                {
                    "status": "in_progress" if position < len(records) else "patches_complete",
                    "patches_complete": position,
                    "patches_total": len(records),
                    "resumed_patches": resumed,
                    "computed_patches": computed,
                    "prediction_rasters_present": len(
                        list((output / "predictions").rglob("*.npz"))
                    ),
                    "input_fingerprints": input_fingerprints,
                },
            )
            print(
                f"FULL checkpoint {position:04d}/{len(records):04d} "
                f"resumed={resumed} computed={computed}",
                flush=True,
            )

    return (
        pd.DataFrame.from_records(metric_rows),
        pd.DataFrame.from_records(match_rows),
        pd.DataFrame.from_records(generation_rows),
    )


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    audit = json.loads(args.data_audit.read_text(encoding="utf-8"))
    if audit.get("status") != "verified" or audit.get("dataset") != "PASTIS-R":
        raise RuntimeError("Full PASTIS-R data audit must be verified before geometry generation")
    expected_patches = int(config["datasets"]["primary"]["expected_scale"]["patches"])
    if int(audit["metadata"]["patches"]) != expected_patches:
        raise RuntimeError("Audited patch count differs from the frozen configuration")
    models = json.loads(args.models.read_text(encoding="utf-8"))
    if set(models) != set(SOURCE_CONDITIONS):
        raise RuntimeError("Empirical model conditions differ from the frozen source conditions")

    records = load_pastis_records(args.data_root, profile="full")
    if len(records) != expected_patches:
        raise RuntimeError(f"Loaded {len(records)} patches, expected {expected_patches}")
    target_edges = pastis_area_edges(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "TARGET_AREA_STRATA.json",
        {
            "policy": config["viability_gate"]["fallback_protocol"]["calibration_policy"][
                "area_policy"
            ],
            "edges_pixels": target_edges,
            "patches": len(records),
        },
    )
    input_fingerprints = {
        "config_sha256": sha256_file(args.config),
        "data_audit_sha256": sha256_file(args.data_audit),
        "models_sha256": sha256_file(args.models),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    metrics, matches, generations = apply_to_pastis_checkpointed(
        records, models, target_edges, args.output, input_fingerprints
    )
    metrics.to_csv(args.output / "FULL_METRICS_PER_PATCH.csv", index=False)
    matches.to_csv(args.output / "FULL_INSTANCE_MATCHES.csv", index=False)
    generations.to_csv(args.output / "FULL_GENERATION_SUMMARY.csv", index=False)
    summary = pastis_summary(metrics, matches)
    summary.to_csv(args.output / "FULL_METRICS_SUMMARY.csv", index=False)
    support = common_support(matches)
    decision = {
        "decision_version": 1,
        "status": "full_geometry_complete",
        "dataset": "PASTIS-R",
        "patches": len(records),
        "reference_parcels": int(
            matches.loc[matches["condition"].eq(next(iter(OUTPUT_CONDITIONS.values())))].shape[0]
        ),
        "conditions": list(OUTPUT_CONDITIONS.values()),
        "prediction_rasters": len(list((args.output / "predictions").rglob("*.npz"))),
        "support": support,
        "labelling": config["viability_gate"]["fallback_protocol"]["labelling_policy"],
        "next_path": "build_frozen_grid_and_spatial_block_registry",
    }
    if decision["prediction_rasters"] != expected_patches * len(OUTPUT_CONDITIONS):
        raise RuntimeError("Full geometry output raster count is incomplete")
    write_json(args.output / "FULL_GEOMETRY_DECISION.json", decision)
    progress = json.loads((args.output / "RUN_PROGRESS.json").read_text(encoding="utf-8"))
    progress.update(status="completed", decision="full_geometry_complete")
    write_json(args.output / "RUN_PROGRESS.json", progress)

    compact_outputs = [
        args.output / "TARGET_AREA_STRATA.json",
        args.output / "FULL_METRICS_PER_PATCH.csv",
        args.output / "FULL_INSTANCE_MATCHES.csv",
        args.output / "FULL_GENERATION_SUMMARY.csv",
        args.output / "FULL_METRICS_SUMMARY.csv",
        args.output / "FULL_GEOMETRY_DECISION.json",
    ]
    prediction_outputs = sorted((args.output / "predictions").rglob("*.npz"))
    write_json(
        args.output / "RUN_MANIFEST.json",
        manifest(
            [args.config, args.data_audit, args.models, Path(__file__)],
            compact_outputs + prediction_outputs,
        ),
    )
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
