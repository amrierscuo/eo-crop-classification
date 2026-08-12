"""Smoke-audit frozen grid round trips on one full PASTIS-R patch per tile."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from direction1_grid_roundtrip import apply_grid_condition
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_DATA = PROJECT_ROOT / "data" / "direction1" / "pastis_r" / "PASTIS-R"
DEFAULT_REGISTRY = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "grid_block_registry"
    / "PATCH_GRID_BLOCK_REGISTRY.csv"
)
DEFAULT_GEOMETRY = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_geometry"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "grid_roundtrip_audit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def continuous_samples(data: Path, patch_id: int) -> dict[str, np.ndarray]:
    s2 = np.load(data / "DATA_S2" / f"S2_{patch_id}.npy", mmap_mode="r")
    s1a = np.load(data / "DATA_S1A" / f"S1A_{patch_id}.npy", mmap_mode="r")
    s1d = np.load(data / "DATA_S1D" / f"S1D_{patch_id}.npy", mmap_mode="r")
    s2_times = sorted({0, len(s2) // 2, len(s2) - 1})
    radar_times_a = sorted({0, len(s1a) // 2, len(s1a) - 1})
    radar_times_d = sorted({0, len(s1d) // 2, len(s1d) - 1})
    return {
        "s2": np.asarray(s2[np.ix_(s2_times, [0, 1, 2, 7])]),
        "s1a": np.asarray(s1a[radar_times_a]),
        "s1d": np.asarray(s1d[radar_times_d]),
    }


def categorical_samples(
    data: Path, geometry: Path, patch_id: int, conditions: list[str]
) -> dict[str, np.ndarray]:
    samples = {
        "semantic": np.load(data / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0],
        "reference_instance": np.load(
            data / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy"
        ),
    }
    for condition in conditions:
        samples[condition] = np.load(
            geometry / "predictions" / condition / f"{patch_id}_instances.npz"
        )["instances"]
    return samples


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    conditions = [item["id"] for item in config["frozen_protocol"]["grid_conditions"]]
    if conditions != [
        "native_reference",
        "lambert93_roundtrip_nearest",
        "lambert93_roundtrip_bilinear",
    ]:
        raise RuntimeError("Grid conditions differ from the implemented frozen contract")
    geometry_conditions = [
        "empirical_rwanda_teacher",
        "empirical_rwanda_single_date",
        "empirical_rwanda_two_date",
    ]
    registry = pd.read_csv(args.registry)
    selected = registry.sort_values(["tile", "patch_id"]).groupby("tile", as_index=False).head(1)
    rows: list[dict[str, Any]] = []
    deterministic = True
    categorical_conditions_identical = True
    continuous_conditions_differ = False
    errors: list[str] = []
    for _, registry_row in selected.iterrows():
        row = registry_row.to_dict()
        patch_id = int(row["patch_id"])
        for sensor, source in continuous_samples(args.data, patch_id).items():
            native = apply_grid_condition(source, row, condition="native_reference", categorical=False)
            if not np.array_equal(native, source):
                errors.append(f"native continuous identity failed: {patch_id}/{sensor}")
            nearest = apply_grid_condition(
                source, row, condition="lambert93_roundtrip_nearest", categorical=False
            )
            bilinear = apply_grid_condition(
                source, row, condition="lambert93_roundtrip_bilinear", categorical=False
            )
            if len(rows) == 0:
                repeat = apply_grid_condition(
                    source, row, condition="lambert93_roundtrip_bilinear", categorical=False
                )
                deterministic &= bool(np.array_equal(bilinear, repeat))
            continuous_conditions_differ |= bool(not np.array_equal(nearest, bilinear))
            for condition, transformed in (
                ("lambert93_roundtrip_nearest", nearest),
                ("lambert93_roundtrip_bilinear", bilinear),
            ):
                delta = transformed.astype(np.float64) - source.astype(np.float64)
                rows.append(
                    {
                        "patch_id": patch_id,
                        "tile": row["tile"],
                        "kind": "continuous",
                        "source": sensor,
                        "condition": condition,
                        "values": int(source.size),
                        "mean_absolute_delta": float(np.mean(np.abs(delta))),
                        "root_mean_square_delta": float(np.sqrt(np.mean(delta**2))),
                        "exact_value_fraction": float(np.mean(delta == 0)),
                        "changed_pixel_fraction": float(
                            np.mean(np.any(delta != 0, axis=tuple(range(delta.ndim - 2))))
                        ),
                    }
                )
        for source_name, source in categorical_samples(
            args.data, args.geometry, patch_id, geometry_conditions
        ).items():
            native = apply_grid_condition(source, row, condition="native_reference", categorical=True)
            nearest = apply_grid_condition(
                source, row, condition="lambert93_roundtrip_nearest", categorical=True
            )
            bilinear_named = apply_grid_condition(
                source, row, condition="lambert93_roundtrip_bilinear", categorical=True
            )
            if not np.array_equal(native, source):
                errors.append(f"native categorical identity failed: {patch_id}/{source_name}")
            categorical_conditions_identical &= bool(np.array_equal(nearest, bilinear_named))
            rows.append(
                {
                    "patch_id": patch_id,
                    "tile": row["tile"],
                    "kind": "categorical",
                    "source": source_name,
                    "condition": "lambert93_roundtrip_categorical_nearest",
                    "values": int(source.size),
                    "mean_absolute_delta": None,
                    "root_mean_square_delta": None,
                    "exact_value_fraction": float(np.mean(nearest == source)),
                    "changed_pixel_fraction": float(np.mean(nearest != source)),
                }
            )
    if not deterministic:
        errors.append("repeated bilinear round trip is not bitwise deterministic")
    if not categorical_conditions_identical:
        errors.append("categorical round trip differs between the two named grid conditions")
    if not continuous_conditions_differ:
        errors.append("nearest and bilinear continuous round trips are unexpectedly identical")

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "GRID_ROUNDTRIP_SMOKE_METRICS.csv"
    audit_path = args.output / "GRID_ROUNDTRIP_AUDIT.json"
    pd.DataFrame.from_records(rows).to_csv(metrics_path, index=False)
    audit = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "patches": [int(value) for value in selected["patch_id"]],
        "tiles": [str(value) for value in selected["tile"]],
        "continuous_sources": ["s2", "s1a", "s1d"],
        "categorical_sources": ["semantic", "reference_instance", *geometry_conditions],
        "native_identity_bitwise": not any("identity failed" in error for error in errors),
        "repeated_roundtrip_bitwise_deterministic": deterministic,
        "categorical_named_conditions_identical": categorical_conditions_identical,
        "continuous_nearest_and_bilinear_differ": continuous_conditions_differ,
        "metrics_rows": len(rows),
        "errors": errors,
    }
    write_json(audit_path, audit)
    outputs = [metrics_path, audit_path]
    inputs = [args.config, args.registry, Path(__file__), PROJECT_ROOT / "src/direction1_grid_roundtrip.py"]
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

