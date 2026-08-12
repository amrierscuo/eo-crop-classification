"""Run feature recomputation and frozen spatial CV from a locked JSON protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_lane_b_features import summarize
from evaluate_lane_b_spatial_cv import evaluate
from lane_b_split_registry import (
    build_registry_from_files,
    load_registry,
    write_registry,
)
from recompute_raster_features import recompute


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "lane_b_v3_protocol.json"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return archive["ids"], archive["features"]


def availability(features: np.ndarray, dates: list[str]) -> dict:
    finite = np.isfinite(features)
    parcel_date_finite = finite.all(axis=2)
    return {
        "finite_value_fraction": float(finite.mean()),
        "complete_parcel_count": int(finite.all(axis=(1, 2)).sum()),
        "observed_parcel_date_count": int(parcel_date_finite.sum()),
        "parcel_date_count": int(parcel_date_finite.size),
        "per_date_observed_parcels": {
            date: int(parcel_date_finite[:, index].sum())
            for index, date in enumerate(dates)
        },
    }


def registry_filename(block_size_metres: float) -> str:
    if not float(block_size_metres).is_integer():
        raise ValueError("Block sizes must be whole metres.")
    return f"spatial_folds_{int(block_size_metres)}m.json"


def validate_protocol(config: dict) -> None:
    names = [condition["name"] for condition in config["conditions"]]
    if len(names) != len(set(names)):
        raise ValueError("Condition names must be unique.")
    if config["reference_condition"] not in names:
        raise ValueError("Reference condition is absent from conditions.")
    for comparison in config["comparisons"]:
        if comparison["reference"] not in names or comparison["alternative"] not in names:
            raise ValueError(f"Unknown condition in comparison {comparison['name']}.")
    if len(config["grid_origin"]) != 2:
        raise ValueError("grid_origin must contain x and y.")
    if len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Seeds must be unique.")
    if not any(
        comparison["name"] == "native_kernel_control"
        for comparison in config["comparisons"]
    ):
        raise ValueError("Protocol must declare native_kernel_control.")


def validate_registry_protocol(
    registry: dict, config: dict, block_size_metres: float
) -> None:
    expected = {
        "group_crs": config["group_crs"],
        "block_size_metres": float(block_size_metres),
        "fold_count": int(config["folds"]),
        "seeds": [int(seed) for seed in config["seeds"]],
        "minimum_class_count": int(config["minimum_class_count"]),
    }
    mismatches = [field for field, value in expected.items() if registry.get(field) != value]
    if mismatches:
        raise ValueError(
            "Frozen registry differs from locked protocol fields: "
            + ", ".join(mismatches)
        )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    result.add_argument("--features-only", action="store_true")
    result.add_argument(
        "--require-existing-registries",
        action="store_true",
        help="Reject evaluation unless every frozen split registry already exists.",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_protocol(config)
    source_manifest_path = project_path(config["source_manifest"])
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    rasters = [
        source_manifest_path.parent / item["raster"]
        for item in source_manifest["items"]
    ]
    missing = [str(path) for path in rasters if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing configured source rasters: {missing}")
    dates = [item["date"] for item in source_manifest["items"]]
    parcels = project_path(config["parcels"])
    feature_directory = project_path(config["feature_output_directory"])
    feature_directory.mkdir(parents=True, exist_ok=True)

    feature_paths = {}
    arrays = {}
    ids_by_condition = {}
    condition_reports = {}
    origin_x, origin_y = map(float, config["grid_origin"])
    for condition in config["conditions"]:
        name = condition["name"]
        output = feature_directory / f"features_{name}.npz"
        report = recompute(
            rasters,
            parcels,
            output,
            id_column=config["id_column"],
            target_crs=condition["target_crs"],
            resolution=float(config["resolution_metres"]),
            origin_x=origin_x,
            origin_y=origin_y,
            resampling=condition["resampling"],
            all_touched=bool(config["all_touched"]),
        )
        ids, features = read_features(output)
        report["availability"] = availability(features, dates)
        feature_paths[name] = output
        arrays[name] = features
        ids_by_condition[name] = ids
        condition_reports[name] = report
        print(f"FEATURES {name} -> {output}", flush=True)

    comparison_reports = {}
    scale = float(config["reflectance_scale"])
    for comparison in config["comparisons"]:
        name = comparison["name"]
        reference_name = comparison["reference"]
        alternative_name = comparison["alternative"]
        if not np.array_equal(ids_by_condition[reference_name], ids_by_condition[alternative_name]):
            raise RuntimeError(f"Parcel ID mismatch in comparison {name}.")
        reference = arrays[reference_name]
        alternative = arrays[alternative_name]
        report = summarize(reference, alternative)
        reference_finite = np.isfinite(reference)
        alternative_finite = np.isfinite(alternative)
        report.update(
            {
                "reference_condition": reference_name,
                "alternative_condition": alternative_name,
                "effect_definition": "alternative minus reference",
                "digital_number_scale_to_reflectance": scale,
                "mean_absolute_difference_reflectance": report[
                    "mean_absolute_difference"
                ]
                * scale,
                "rmse_reflectance": report["root_mean_square_difference"] * scale,
                "finite_only_reference_values": int(
                    (reference_finite & ~alternative_finite).sum()
                ),
                "finite_only_alternative_values": int(
                    (~reference_finite & alternative_finite).sum()
                ),
            }
        )
        comparison_reports[name] = report
        (feature_directory / f"comparison_{name}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    reference_name = config["reference_condition"]
    native_control = next(
        comparison
        for comparison in config["comparisons"]
        if comparison["name"] == "native_kernel_control"
    )
    feature_report = {
        "status": "completed",
        "version": config["version"],
        "study_id": config["study_id"],
        "protocol_config": str(config_path),
        "protocol_config_sha256": sha256(config_path),
        "source_manifest": str(source_manifest_path.resolve()),
        "source_manifest_sha256": sha256(source_manifest_path),
        "parcel_count": int(arrays[reference_name].shape[0]),
        "time_steps": int(arrays[reference_name].shape[1]),
        "band_count": int(arrays[reference_name].shape[2]),
        "band_order": source_manifest["output_bands"],
        "dates": dates,
        "native_grid_control_exact": bool(
            np.array_equal(
                arrays[native_control["reference"]],
                arrays[native_control["alternative"]],
                equal_nan=True,
            )
        ),
        "conditions": condition_reports,
        "comparisons": comparison_reports,
    }
    feature_report_path = feature_directory / "LANE_B_FEATURE_REPORT.json"
    feature_report_path.write_text(
        json.dumps(feature_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.features_only:
        print(feature_report_path)
        return 0

    registry_directory = project_path(config["split_registry_directory"])
    evaluation_directory = project_path(config["evaluation_output_directory"])
    evaluation_directory.mkdir(parents=True, exist_ok=True)
    evaluation_records = {}
    for block_size in map(float, config["block_sizes_metres"]):
        registry_path = registry_directory / registry_filename(block_size)
        if registry_path.is_file():
            registry = load_registry(registry_path)
        else:
            if args.require_existing_registries:
                raise FileNotFoundError(f"Frozen split registry missing: {registry_path}")
            registry = build_registry_from_files(
                feature_paths[reference_name],
                parcels,
                id_column=config["id_column"],
                label_column=config["label_column"],
                group_crs=config["group_crs"],
                block_size_metres=block_size,
                seeds=config["seeds"],
                fold_count=config["folds"],
                minimum_class_count=config["minimum_class_count"],
            )
            write_registry(registry, registry_path)
        validate_registry_protocol(registry, config, block_size)
        report = evaluate(
            feature_paths,
            parcels,
            id_column=config["id_column"],
            label_column=config["label_column"],
            reference_condition=reference_name,
            seeds=None,
            folds=None,
            block_size_metres=None,
            minimum_class_count=config["minimum_class_count"],
            trees=config["trees"],
            split_registry=registry,
        )
        key = f"{int(block_size)}m"
        output = evaluation_directory / f"LANE_B_SPATIAL_CV_{key}.json"
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        evaluation_records[key] = {
            "report": str(output.resolve()),
            "registry": str(registry_path.resolve()),
            "registry_groups_sha256": registry["groups_sha256"],
            "condition_summary": report["condition_summary"],
            "paired_deltas": report["paired_deltas"],
        }
        print(f"EVALUATION {key} -> {output}", flush=True)

    master = {
        "status": "completed",
        "version": config["version"],
        "study_id": config["study_id"],
        "protocol_config": str(config_path),
        "protocol_config_sha256": sha256(config_path),
        "feature_report": str(feature_report_path.resolve()),
        "evaluations": evaluation_records,
    }
    master_path = evaluation_directory / "LANE_B_PROTOCOL_REPORT.json"
    master_path.write_text(
        json.dumps(master, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(master_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
