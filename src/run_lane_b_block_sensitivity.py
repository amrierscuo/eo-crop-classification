"""Run frozen 1/2/5 km Lane B spatial-block sensitivity when requested.

The script is intentionally separate from the completed v2 outputs. It first
creates immutable split registries (or validates existing ones), then evaluates
the same feature conditions against every requested block size. Use
``--prepare-registries-only`` to freeze folds without fitting classifiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_lane_b_spatial_cv import evaluate
from lane_b_split_registry import (
    build_registry_from_files,
    load_registry,
    write_registry,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "lane_b_block_sensitivity.json"


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def registry_name(block_size_metres: float) -> str:
    if not float(block_size_metres).is_integer():
        raise ValueError("Configured block sizes must be whole metres.")
    return f"spatial_folds_{int(block_size_metres)}m.json"


def load_or_create_registry(config: dict, block_size_metres: float) -> tuple[dict, Path]:
    registry_path = resolve_project_path(config["registry_directory"]) / registry_name(
        block_size_metres
    )
    reference = resolve_project_path(
        config["feature_paths"][config["reference_condition"]]
    )
    candidate = build_registry_from_files(
        reference,
        resolve_project_path(config["parcels"]),
        id_column=config["id_column"],
        label_column=config["label_column"],
        group_crs=config["group_crs"],
        block_size_metres=block_size_metres,
        seeds=config["seeds"],
        fold_count=config["folds"],
        minimum_class_count=config["minimum_class_count"],
    )
    if registry_path.is_file():
        registry = load_registry(registry_path)
        if registry != candidate:
            raise ValueError(
                f"Existing frozen registry differs from the locked protocol: "
                f"{registry_path}"
            )
        return registry, registry_path
    write_registry(candidate, registry_path)
    return candidate, registry_path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    result.add_argument(
        "--block-size-metres",
        nargs="+",
        type=float,
        help="Optional subset; defaults to every configured size.",
    )
    result.add_argument("--prepare-registries-only", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_sizes = [float(value) for value in config["block_sizes_metres"]]
    sizes = args.block_size_metres or configured_sizes
    unknown = sorted(set(sizes) - set(configured_sizes))
    if unknown:
        raise ValueError(f"Block sizes absent from locked config: {unknown}")

    feature_paths = {
        name: resolve_project_path(value)
        for name, value in config["feature_paths"].items()
    }
    output_directory = resolve_project_path(config["output_directory"])
    run_reports = {}
    registry_records = {}
    for block_size in sizes:
        registry, registry_path = load_or_create_registry(config, block_size)
        key = f"{int(block_size)}m"
        registry_records[key] = {
            "path": str(registry_path.resolve()),
            "parcel_ids_sha256": registry["parcel_ids_sha256"],
            "groups_sha256": registry["groups_sha256"],
            "geometry_sha256": registry["geometry_sha256"],
            "spatial_group_count": registry["spatial_group_count"],
        }
        print(
            f"FROZEN {key}: {registry['spatial_group_count']} groups -> "
            f"{registry_path}",
            flush=True,
        )
        if args.prepare_registries_only:
            continue
        report = evaluate(
            feature_paths,
            resolve_project_path(config["parcels"]),
            id_column=config["id_column"],
            label_column=config["label_column"],
            reference_condition=config["reference_condition"],
            seeds=None,
            folds=None,
            block_size_metres=None,
            minimum_class_count=config["minimum_class_count"],
            trees=config["trees"],
            split_registry=registry,
        )
        output = output_directory / f"LANE_B_SPATIAL_CV_{key}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        run_reports[key] = report
        print(f"EVALUATED {key} -> {output}", flush=True)

    summary = {
        "status": "registries_prepared" if args.prepare_registries_only else "completed",
        "version": config["version"],
        "config": str(config_path),
        "effect_definition": "alternative condition minus utm30_nearest",
        "registries": registry_records,
        "condition_summary_by_block_size": {
            size: report["condition_summary"] for size, report in run_reports.items()
        },
        "paired_deltas_by_block_size": {
            size: report["paired_deltas"] for size, report in run_reports.items()
        },
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "LANE_B_BLOCK_SENSITIVITY_REPORT.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
