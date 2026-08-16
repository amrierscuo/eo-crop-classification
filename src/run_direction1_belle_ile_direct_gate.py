"""Run the frozen direct Direction-2 segmentation gate on Belle-Ile imagery."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.features import rasterize
from skimage.segmentation import find_boundaries

from direction1_belle_ile_bridge import (
    direct_gate_decision,
    infer_tiled_logits,
    rgbnir_quality,
    select_temporal_pair,
)
from direction1_geometry_gate import instance_match_records
from direction2_core import (
    boundary_metrics,
    fuse_teacher_and_boundary,
    load_ftw_teacher,
    make_boundary_model,
    seed_everything,
    semantic_to_instances,
    sha256_file,
    write_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_belle_ile_direct_gate_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "belle_ile_direct_gate"
CONDITIONS = (
    "official_ftw_ccby_zero_shot",
    "fused_teacher_plus_rwanda_boundary_single_date",
    "fused_teacher_plus_rwanda_boundary_two_date",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def portable(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def verify_file(path: Path, expected_hash: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != expected_hash:
        raise RuntimeError(f"SHA-256 mismatch for {label}: {path}\nexpected={expected_hash}\nactual={actual}")


def verify_frozen_contracts(config: dict[str, Any]) -> dict[str, Any]:
    for item in config["contracts"]:
        verify_file(PROJECT_ROOT / item["path"], item["sha256"], item["path"])

    source_manifest_path = PROJECT_ROOT / config["inputs"]["source_manifest"]
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    raster_directory = PROJECT_ROOT / config["inputs"]["raster_directory"]
    for item in source_manifest["items"]:
        verify_file(raster_directory / item["raster"], item["sha256"], item["raster"])

    model_contract_path = PROJECT_ROOT / config["inputs"]["model_contract"]
    model_contract = json.loads(model_contract_path.read_text(encoding="utf-8"))
    for model in model_contract["models"]:
        verify_file(PROJECT_ROOT / model["checkpoint"], model["checkpoint_sha256"], model["id"])
    return {"source_manifest": source_manifest, "model_contract": model_contract}


def raster_profile_and_band_indices(path: Path, band_order: list[str]) -> tuple[dict[str, Any], list[int]]:
    with rasterio.open(path) as dataset:
        descriptions = list(dataset.descriptions)
        missing = [band for band in band_order if band not in descriptions]
        if missing:
            raise RuntimeError(f"Missing bands {missing} in {path}")
        profile = dataset.profile.copy()
        profile["transform"] = dataset.transform
        profile["crs"] = dataset.crs
        indices = [descriptions.index(band) + 1 for band in band_order]
    return profile, indices


def read_model_bands(path: Path, band_order: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    profile, indices = raster_profile_and_band_indices(path, band_order)
    with rasterio.open(path) as dataset:
        image = dataset.read(indices)
    return image, profile


def assert_same_grid(reference: dict[str, Any], current: dict[str, Any], path: Path) -> None:
    keys = ("width", "height", "crs", "transform")
    mismatch = {key: (reference[key], current[key]) for key in keys if reference[key] != current[key]}
    if mismatch:
        raise RuntimeError(f"Raster grid mismatch for {path}: {mismatch}")


def select_inputs(
    source_manifest: dict[str, Any],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    raster_directory = PROJECT_ROOT / config["inputs"]["raster_directory"]
    band_order = list(config["temporal_adapter"]["band_order"])
    quality_policy = config["temporal_adapter"]
    records: list[dict[str, Any]] = []
    reference_profile: dict[str, Any] | None = None
    for index, item in enumerate(source_manifest["items"], start=1):
        path = raster_directory / item["raster"]
        image, profile = read_model_bands(path, band_order)
        if reference_profile is None:
            reference_profile = profile
        else:
            assert_same_grid(reference_profile, profile, path)
        quality = rgbnir_quality(
            image,
            np.ones(image.shape[1:], dtype=bool),
            quality_policy,
        )
        records.append(
            {
                "date": item["date"],
                "path": portable(path),
                "raster": item["raster"],
                "sha256": item["sha256"],
                **quality,
            }
        )
        print(f"quality {index:02d}/{len(source_manifest['items']):02d} {item['date']}", flush=True)
    if reference_profile is None:
        raise RuntimeError("The source manifest contains no observations")

    early, late = select_temporal_pair(records)
    for record in records:
        record["selected_window"] = (
            "early" if record["path"] == early["path"] else "late" if record["path"] == late["path"] else ""
        )
    early_image, early_profile = read_model_bands(PROJECT_ROOT / early["path"], band_order)
    late_image, late_profile = read_model_bands(PROJECT_ROOT / late["path"], band_order)
    assert_same_grid(reference_profile, early_profile, PROJECT_ROOT / early["path"])
    assert_same_grid(reference_profile, late_profile, PROJECT_ROOT / late["path"])
    divisor = float(config["temporal_adapter"]["reflectance_divisor"])
    single = np.ascontiguousarray(late_image.astype(np.float32) / divisor)
    stacked = np.ascontiguousarray(
        np.concatenate([late_image, early_image], axis=0).astype(np.float32) / divisor
    )
    selection = {
        "early": {key: early[key] for key in ("date", "path", "sha256", "quality_score")},
        "late": {key: late[key] for key in ("date", "path", "sha256", "quality_score")},
        "crop_labels_or_reference_geometry_consulted": False,
    }
    return single, stacked, reference_profile, pd.DataFrame(records), selection


def load_refiner(
    model_record: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, float]:
    path = PROJECT_ROOT / model_record["checkpoint"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    in_channels = int(model_record["input_channels"])
    model = make_boundary_model(in_channels=in_channels, encoder=str(model_record["encoder"]))
    model.load_state_dict(payload["model_state"], strict=True)
    threshold = float(payload["threshold"])
    expected = float(model_record["selected_threshold"])
    if not np.isclose(threshold, expected):
        raise RuntimeError(
            f"Checkpoint threshold mismatch for {model_record['id']}: {threshold} != {expected}"
        )
    return model.to(device).eval(), threshold


def cache_key(
    config_path: Path,
    model_record: dict[str, Any],
    selection: dict[str, Any],
) -> str:
    payload = {
        "version": 1,
        "config_sha256": sha256_file(config_path),
        "model_sha256": model_record["checkpoint_sha256"],
        "selection": selection,
        "inference": json.loads(config_path.read_text(encoding="utf-8"))["inference"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def cached_or_run(
    path: Path,
    expected_key: str,
    force: bool,
    callback: Callable[[], np.ndarray],
) -> np.ndarray:
    if path.is_file() and not force:
        with np.load(path) as archive:
            actual_key = str(archive["cache_key"].item())
            if actual_key != expected_key:
                raise RuntimeError(f"Stale cache requires --force: {path}")
            return archive["probabilities"].astype(np.float32, copy=False)
    probabilities = callback().astype(np.float32, copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cache_key=np.asarray(expected_key), probabilities=probabilities)
    return probabilities


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=0, keepdims=True)
    values = np.exp(shifted)
    return (values / np.maximum(values.sum(axis=0, keepdims=True), 1e-8)).astype(np.float32)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def infer_models(
    config_path: Path,
    config: dict[str, Any],
    model_contract: dict[str, Any],
    single: np.ndarray,
    stacked: np.ndarray,
    selection: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    force: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    inference = config["inference"]
    models = {record["id"]: record for record in model_contract["models"]}

    def tiled(model: torch.nn.Module, image: np.ndarray, channels: int) -> np.ndarray:
        return infer_tiled_logits(
            model,
            image,
            device,
            output_channels=channels,
            tile_size=int(inference["tile_size"]),
            stride=int(inference["stride"]),
            batch_size=batch_size,
            edge_floor=float(inference["blend_edge_floor"]),
        )

    teacher_record = models[CONDITIONS[0]]

    def run_teacher() -> np.ndarray:
        print("inference 1/3 FTW teacher", flush=True)
        model = load_ftw_teacher(PROJECT_ROOT / teacher_record["checkpoint"], device)
        result = softmax(tiled(model, stacked, 3))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    teacher = cached_or_run(
        output_dir / "cache" / "teacher_probabilities.npz",
        cache_key(config_path, teacher_record, selection),
        force,
        run_teacher,
    )

    single_record = models["rwanda_boundary_single_date"]
    single_threshold = float(single_record["selected_threshold"])

    def run_single() -> np.ndarray:
        nonlocal single_threshold
        print("inference 2/3 Rwanda single-date refiner", flush=True)
        model, single_threshold = load_refiner(single_record, device)
        result = sigmoid(tiled(model, single, 1)[0])
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    single_boundary = cached_or_run(
        output_dir / "cache" / "single_boundary_probability.npz",
        cache_key(config_path, single_record, selection),
        force,
        run_single,
    )

    two_record = models["rwanda_boundary_two_date"]
    two_threshold = float(two_record["selected_threshold"])

    def run_two() -> np.ndarray:
        nonlocal two_threshold
        print("inference 3/3 Rwanda two-date refiner", flush=True)
        model, two_threshold = load_refiner(two_record, device)
        result = sigmoid(tiled(model, stacked, 1)[0])
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    two_boundary = cached_or_run(
        output_dir / "cache" / "two_boundary_probability.npz",
        cache_key(config_path, two_record, selection),
        force,
        run_two,
    )
    return teacher, single_boundary, two_boundary, single_threshold, two_threshold


def reference_masks(
    config: dict[str, Any],
    profile: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    path = PROJECT_ROOT / config["inputs"]["reference_parcels"]
    parcels = gpd.read_file(path)
    if "ID" not in parcels or parcels["ID"].isna().any():
        raise RuntimeError("Belle-Ile reference parcels require a complete ID field")
    identifiers = parcels["ID"].astype(np.int64)
    if identifiers.duplicated().any() or (identifiers <= 0).any():
        raise RuntimeError("Belle-Ile reference parcel IDs must be unique positive integers")
    parcels = parcels.assign(ID=identifiers).to_crs(profile["crs"]).sort_values("ID")
    reference = rasterize(
        ((geometry, int(identifier)) for geometry, identifier in zip(parcels.geometry, parcels["ID"], strict=True)),
        out_shape=(int(profile["height"]), int(profile["width"])),
        transform=profile["transform"],
        fill=0,
        dtype="int32",
        all_touched=False,
    )
    present, counts = np.unique(reference[reference > 0], return_counts=True)
    area_by_id = {int(identifier): int(area) for identifier, area in zip(present, counts, strict=True)}
    minimum = int(config["inference"]["minimum_instance_area_pixels"])
    small = sorted(identifier for identifier, area in area_by_id.items() if area < minimum)
    if small:
        reference[np.isin(reference, np.asarray(small, dtype=np.int32))] = 0
    evaluated_ids = {int(value) for value in np.unique(reference) if value > 0}
    vector_ids = {int(value) for value in parcels["ID"]}
    audit = {
        "vector_parcels": len(vector_ids),
        "rasterized_before_minimum_area": len(area_by_id),
        "not_rasterized_ids": sorted(vector_ids - set(area_by_id)),
        "minimum_instance_area_pixels": minimum,
        "excluded_below_minimum_ids": small,
        "evaluated_reference_parcels": len(evaluated_ids),
        "evaluated_reference_pixels": int((reference > 0).sum()),
    }
    return reference.astype(np.int32), audit


def classification_contract(
    config: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, int], list[int]]:
    parcels = gpd.read_file(PROJECT_ROOT / config["inputs"]["classification_parcels"])
    required = {"parcel_id", "class_id", "class_name"}
    if not required.issubset(parcels.columns):
        raise RuntimeError(f"Classification parcels miss columns: {sorted(required - set(parcels.columns))}")
    metadata = {
        int(row.parcel_id): {"class_id": int(row.class_id), "class_name": str(row.class_name)}
        for row in parcels.itertuples()
    }
    registry = json.loads(
        (PROJECT_ROOT / config["inputs"]["spatial_split_registry"]).read_text(encoding="utf-8")
    )
    parcel_ids = [int(value) for value in registry["parcel_ids"]]
    seed = int(config["inputs"]["spatial_split_seed"])
    assignment = next((item for item in registry["assignments"] if int(item["seed"]) == seed), None)
    if assignment is None:
        raise RuntimeError(f"Spatial split seed {seed} is absent from the registry")
    folds = [int(value) for value in assignment["fold_by_parcel"]]
    if len(parcel_ids) != len(folds) or not set(parcel_ids).issubset(metadata):
        raise RuntimeError("Spatial split parcel IDs do not align with classification metadata")
    fold_by_id = dict(zip(parcel_ids, folds, strict=True))
    return metadata, fold_by_id, parcel_ids


def write_raster(path: Path, values: np.ndarray, profile: dict[str, Any]) -> None:
    output = profile.copy()
    output.update(
        driver="GTiff",
        count=1,
        dtype=str(values.dtype),
        nodata=None,
        compress="deflate",
        predictor=1,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **output) as dataset:
        dataset.write(values, 1)


def evaluate(
    config: dict[str, Any],
    profile: dict[str, Any],
    reference: np.ndarray,
    teacher: np.ndarray,
    single_boundary: np.ndarray,
    two_boundary: np.ndarray,
    single_threshold: float,
    two_threshold: float,
    metadata: dict[int, dict[str, Any]],
    fold_by_id: dict[int, int],
    eligible_ids: list[int],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    gate_rule = config["gate"]
    minimum_area = int(config["inference"]["minimum_instance_area_pixels"])
    match_iou = float(gate_rule["instance_match_iou"])
    truth_boundary = find_boundaries(reference, connectivity=1, mode="inner", background=0)
    dummy_crop_semantic = (reference > 0).astype(np.uint8)
    eligible = set(eligible_ids)
    reference_ids = {int(value) for value in np.unique(reference) if value > 0}
    probability_by_condition = {
        CONDITIONS[0]: teacher,
        CONDITIONS[1]: fuse_teacher_and_boundary(teacher, single_boundary, single_threshold),
        CONDITIONS[2]: fuse_teacher_and_boundary(teacher, two_boundary, two_threshold),
    }
    summary_rows: list[dict[str, Any]] = []
    all_match_rows: list[dict[str, Any]] = []
    matched_by_condition: dict[str, set[int]] = {}
    semantic_maps: dict[str, np.ndarray] = {}
    valid = np.ones(reference.shape, dtype=bool)

    for condition, probabilities in probability_by_condition.items():
        print(f"evaluate {condition}", flush=True)
        semantic = np.argmax(probabilities, axis=0).astype(np.uint8)
        instances = semantic_to_instances(semantic, minimum_area_pixels=minimum_area)
        semantic_maps[condition] = semantic
        write_raster(output_dir / f"{condition}_semantic.tif", semantic, profile)
        write_raster(output_dir / f"{condition}_instances.tif", instances.astype(np.int32), profile)
        records, object_summary = instance_match_records(
            reference,
            instances,
            dummy_crop_semantic,
            match_iou,
        )
        by_id = {int(record["reference_instance_id"]): record for record in records}
        for identifier in sorted(reference_ids | eligible):
            base = by_id.get(
                identifier,
                {
                    "reference_instance_id": identifier,
                    "predicted_instance_id": None,
                    "reference_area_pixels": 0,
                    "assigned_iou": 0.0,
                    "matched": False,
                },
            )
            class_record = metadata.get(identifier)
            all_match_rows.append(
                {
                    "condition": condition,
                    "reference_parcel_id": identifier,
                    "predicted_instance_id": base["predicted_instance_id"],
                    "reference_area_pixels": int(base["reference_area_pixels"]),
                    "assigned_iou": float(base["assigned_iou"]),
                    "matched": bool(base["matched"]),
                    "classification_eligible": identifier in eligible,
                    "class_id": class_record["class_id"] if class_record else None,
                    "class_name": class_record["class_name"] if class_record else None,
                    "fold": fold_by_id.get(identifier),
                    "reference_status": "evaluated" if identifier in reference_ids else "not_rasterized_or_too_small",
                }
            )
        matched_eligible = {
            int(record["reference_instance_id"])
            for record in records
            if bool(record["matched"]) and int(record["reference_instance_id"]) in eligible
        }
        matched_by_condition[condition] = matched_eligible
        fold_counts = {
            fold: sum(fold_by_id[identifier] == fold for identifier in matched_eligible)
            for fold in range(5)
        }
        boundary = semantic == 2
        row: dict[str, Any] = {
            "condition": condition,
            **object_summary,
            "matched_classification_parcels": len(matched_eligible),
            "eligible_classification_parcels": len(eligible),
            "classification_match_rate": len(matched_eligible) / len(eligible),
            "minimum_matches_in_any_fold": min(fold_counts.values()),
            **{f"matched_fold_{fold}": value for fold, value in fold_counts.items()},
        }
        for tolerance in (0, 1, 2):
            metrics = boundary_metrics(truth_boundary, boundary, valid, tolerance_pixels=tolerance)
            row.update({f"boundary_{name}_tol{tolerance}": value for name, value in metrics.items()})
        summary_rows.append(row)

    common_ids = set.intersection(*(matched_by_condition[condition] for condition in CONDITIONS))
    common_rows = [
        {
            "parcel_id": identifier,
            "class_id": metadata[identifier]["class_id"],
            "class_name": metadata[identifier]["class_name"],
            "fold": fold_by_id[identifier],
        }
        for identifier in sorted(common_ids)
    ]
    summaries = pd.DataFrame(summary_rows)
    matches = pd.DataFrame(all_match_rows)
    common = pd.DataFrame(common_rows, columns=["parcel_id", "class_id", "class_name", "fold"])
    decision = direct_gate_decision(summary_rows, common_rows, gate_rule)
    return summaries, matches, common, decision, semantic_maps


def render_examples(
    late_input: np.ndarray,
    reference: np.ndarray,
    semantic_maps: dict[str, np.ndarray],
    path: Path,
) -> None:
    rgb = np.moveaxis(late_input[:3], 0, -1)
    finite = rgb[np.isfinite(rgb) & (rgb > 0)]
    high = float(np.percentile(finite, 99)) if finite.size else 1.0
    rgb = np.clip(rgb / max(high, 1e-6), 0, 1) ** 0.8
    truth_boundary = find_boundaries(reference, connectivity=1, mode="inner", background=0)
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Selected late Sentinel-2 RGB")
    axes[0, 1].imshow(rgb)
    axes[0, 1].imshow(np.ma.masked_where(~truth_boundary, truth_boundary), cmap="autumn", alpha=0.9)
    axes[0, 1].set_title("Official parcel boundaries")
    axes[0, 2].imshow(reference > 0, cmap="Greys", vmin=0, vmax=1)
    axes[0, 2].set_title("Reference field support")
    titles = ("FTW teacher", "Teacher + Rwanda single-date", "Teacher + Rwanda two-date")
    for axis, condition, title in zip(axes[1], CONDITIONS, titles, strict=True):
        axis.imshow(semantic_maps[condition], cmap="viridis", vmin=0, vmax=2)
        axis.set_title(title)
    for axis in axes.ravel():
        axis.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def render_summary(summary: pd.DataFrame, common_count: int, config: dict[str, Any], path: Path) -> None:
    labels = ["FTW", "FTW + 1 date", "FTW + 2 dates"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].bar(labels, summary["matched_classification_parcels"], color=("#4472c4", "#70ad47", "#ed7d31"))
    axes[0].axhline(
        config["gate"]["minimum_matched_classification_parcels_per_condition"],
        color="black",
        linestyle="--",
        label="pre-registered minimum",
    )
    axes[0].set_ylabel("Matched classification parcels")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].legend(frameon=False)
    axes[1].bar(labels, summary["classification_match_rate"] * 100, color=("#4472c4", "#70ad47", "#ed7d31"))
    axes[1].axhline(
        config["gate"]["minimum_classification_match_rate_per_condition"] * 100,
        color="black",
        linestyle="--",
    )
    axes[1].set_ylabel("Classification parcel match rate (%)")
    axes[1].tick_params(axis="x", rotation=12)
    figure.suptitle(f"Belle-Ile direct segmentation gate — common support: {common_count} parcels")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(
    path: Path,
    selection: dict[str, Any],
    summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    columns = [
        "condition",
        "matched_classification_parcels",
        "classification_match_rate",
        "minimum_matches_in_any_fold",
        "object_f1",
        "boundary_f1_tol1",
    ]
    table = summary[columns].copy()
    table["classification_match_rate"] = table["classification_match_rate"].map(lambda value: f"{value:.3f}")
    for column in ("object_f1", "boundary_f1_tol1"):
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    headers = [str(column) for column in table.columns]
    markdown_rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for values in table.itertuples(index=False, name=None):
        markdown_rows.append(
            "| "
            + " | ".join(str(value).replace("|", "\\|") for value in values)
            + " |"
        )
    markdown_table = "\n".join(markdown_rows)
    common_count = int(decision["common_support"]["classification_parcels"])
    common_label = "parcel" if common_count == 1 else "parcels"
    content = f"""# Direct Belle-Ile segmentation gate

Status: **{decision['status']}**. Next path: `{decision['next_path']}`.

This is a frozen zero-shot cross-domain evaluation. The thresholds in the configuration were fixed before inference and were not changed after seeing the outputs. Temporal quality selection used the full raster scene and consulted neither crop classes nor reference parcel geometry.

- Early observation: {selection['early']['date']} (`{selection['early']['path']}`)
- Late observation: {selection['late']['date']} (`{selection['late']['path']}`)
- Common classification support: {common_count} {common_label}
- Crop classes with at least ten common matches: {decision['common_support']['crop_classes_with_at_least_ten_matches']}

## Conditions

{markdown_table}

## Interpretation

The gate is a support decision, not a crop-classification score. A pass authorizes a direct Belle-Ile classification comparison on parcels matched under all three segmentation conditions. A failure remains an informative domain-shift result and keeps the existing PASTIS empirical geometry experiment as the primary Direction 1 analysis.
"""
    path.write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("status") != "frozen_before_inference":
        raise RuntimeError("The Belle-Ile gate configuration is not frozen_before_inference")
    seed_everything(int(config["seed"]))
    print("verify frozen data and model contracts", flush=True)
    verified = verify_frozen_contracts(config)
    if args.verify_only:
        print(json.dumps({"status": "verified", "config": portable(args.config)}, indent=2))
        return 0

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    single, stacked, profile, temporal_frame, selection = select_inputs(
        verified["source_manifest"], config
    )
    temporal_frame.to_csv(output_dir / "TEMPORAL_SELECTION.csv", index=False)
    write_json(output_dir / "TEMPORAL_SELECTION.json", selection)
    print(
        f"selected early={selection['early']['date']} late={selection['late']['date']}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(args.batch_size or config["inference"]["batch_size"])
    teacher, single_boundary, two_boundary, single_threshold, two_threshold = infer_models(
        args.config,
        config,
        verified["model_contract"],
        single,
        stacked,
        selection,
        output_dir,
        device,
        batch_size,
        args.force,
    )
    reference, reference_audit = reference_masks(config, profile)
    write_json(output_dir / "REFERENCE_AUDIT.json", reference_audit)
    write_raster(output_dir / "reference_instances.tif", reference, profile)
    metadata, fold_by_id, eligible_ids = classification_contract(config)
    summary, matches, common, decision, semantic_maps = evaluate(
        config,
        profile,
        reference,
        teacher,
        single_boundary,
        two_boundary,
        single_threshold,
        two_threshold,
        metadata,
        fold_by_id,
        eligible_ids,
        output_dir,
    )
    summary.to_csv(output_dir / "CONDITION_SUMMARY.csv", index=False)
    matches.to_csv(output_dir / "MATCHES.csv", index=False)
    common.to_csv(output_dir / "COMMON_CLASSIFICATION_SUPPORT.csv", index=False)
    write_json(output_dir / "GATE_DECISION.json", decision)
    render_examples(single, reference, semantic_maps, output_dir / "geometry_examples.png")
    render_summary(summary, len(common), config, output_dir / "gate_summary.png")
    write_report(output_dir / "GATE_REPORT.md", selection, summary, decision)

    artifact_names = [
        "TEMPORAL_SELECTION.csv",
        "TEMPORAL_SELECTION.json",
        "REFERENCE_AUDIT.json",
        "reference_instances.tif",
        "CONDITION_SUMMARY.csv",
        "MATCHES.csv",
        "COMMON_CLASSIFICATION_SUPPORT.csv",
        "GATE_DECISION.json",
        "GATE_REPORT.md",
        "geometry_examples.png",
        "gate_summary.png",
        *[f"{condition}_semantic.tif" for condition in CONDITIONS],
        *[f"{condition}_instances.tif" for condition in CONDITIONS],
    ]
    manifest = {
        "manifest_version": 1,
        "status": "completed",
        "study_id": config["study_id"],
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "inputs": {
            "config": portable(args.config),
            "config_sha256": sha256_file(args.config),
            "source_manifest": config["inputs"]["source_manifest"],
            "source_manifest_sha256": sha256_file(PROJECT_ROOT / config["inputs"]["source_manifest"]),
            "model_contract": config["inputs"]["model_contract"],
            "model_contract_sha256": sha256_file(PROJECT_ROOT / config["inputs"]["model_contract"]),
            "classification_parcels": len(eligible_ids),
        },
        "adapter": {
            "band_order": config["temporal_adapter"]["band_order"],
            "stacked_order": "late R,G,B,NIR then early R,G,B,NIR",
            "reflectance_divisor": config["temporal_adapter"]["reflectance_divisor"],
            "quality_support": config["temporal_adapter"]["quality_support"],
            "selection": selection,
        },
        "thresholds": {
            "single_boundary": single_threshold,
            "two_boundary": two_threshold,
            "instance_match_iou": config["gate"]["instance_match_iou"],
        },
        "decision": decision["status"],
        "artifacts": [
            {"path": portable(output_dir / name), "sha256": sha256_file(output_dir / name)}
            for name in artifact_names
        ],
        "caches": [
            {
                "path": portable(path),
                "sha256": sha256_file(path),
            }
            for path in sorted((output_dir / "cache").glob("*.npz"))
        ],
    }
    write_json(output_dir / "RUN_MANIFEST.json", manifest)
    print(
        json.dumps(
            {
                "decision": decision["status"],
                "next_path": decision["next_path"],
                "common_parcels": len(common),
                "output": str(output_dir),
                "elapsed_seconds": manifest["runtime"]["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
