"""Run the frozen Direction 2 models zero-shot on PASTIS100 geometry."""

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
import torch
import torch.nn.functional as F

from direction1_geometry_gate import (
    MODEL_BANDS,
    PASTIS_S2_BANDS,
    instance_match_records,
    prepare_direction2_inputs,
    reference_geometry,
    select_temporal_observations,
)
from direction2_core import (
    bootstrap_mean_ci,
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
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_MODEL_CONTRACT = PROJECT_ROOT / "notebook_outputs" / "02_direction" / "full" / "DIRECTION1_MODEL_CONTRACT.json"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis100" / "PASTIS-R"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "viability_gate"
SEED = 20260812
CONDITIONS = (
    "official_ftw_ccby_zero_shot",
    "fused_teacher_plus_rwanda_boundary_single_date",
    "fused_teacher_plus_rwanda_boundary_two_date",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def dates_from_metadata(value: Any) -> list[int]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError(f"Expected dates-S2 dictionary, got {type(value).__name__}")
    return [int(value[key]) for key in sorted(value, key=lambda item: int(item))]


def selected_metadata(metadata: gpd.GeoDataFrame, profile: str) -> gpd.GeoDataFrame:
    ordered = metadata.sort_values(["Fold", "ID_PATCH"]).reset_index(drop=True)
    if profile == "smoke":
        return ordered.groupby("Fold", sort=True, as_index=False).head(1).reset_index(drop=True)
    return ordered


def load_adapted_records(
    data_root: Path,
    profile: str,
    reflectance_divisor: float,
    quality_policy: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    metadata = gpd.read_file(data_root / "metadata.geojson")
    metadata["Fold"] = metadata["Fold"].astype(int)
    metadata = selected_metadata(metadata, profile)
    records: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    for position, row in metadata.iterrows():
        patch_id = int(row["ID_PATCH"])
        image = np.load(data_root / "DATA_S2" / f"S2_{patch_id}.npy").astype(np.float32)
        crop_semantic = np.load(data_root / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0].astype(np.uint8)
        raw_instance = np.load(data_root / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy").astype(np.int32)
        dates = dates_from_metadata(row["dates-S2"])
        selection = select_temporal_observations(image, dates, quality_policy)
        single, stacked = prepare_direction2_inputs(image, selection, reflectance_divisor)
        reference_instances, reference_semantic = reference_geometry(raw_instance, crop_semantic)
        records.append(
            {
                "patch_id": patch_id,
                "fold": int(row["Fold"]),
                "tile": str(row["TILE"]),
                "single": single,
                "stacked": stacked,
                "crop_semantic": crop_semantic,
                "reference_instances": reference_instances,
                "reference_semantic": reference_semantic,
            }
        )
        temporal_rows.append(
            {
                "patch_id": patch_id,
                "fold": int(row["Fold"]),
                "tile": str(row["TILE"]),
                **selection,
            }
        )
        print(f"prepare {position + 1:03d}/{len(metadata):03d} patch={patch_id}", flush=True)
    return records, pd.DataFrame(temporal_rows)


def infer_probabilities(
    model: torch.nn.Module,
    inputs: list[np.ndarray],
    output_channels: int,
    device: torch.device,
    batch_size: int,
    label: str,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(np.stack(inputs[start : start + batch_size])).to(device)
            batch = F.interpolate(batch, size=(256, 256), mode="bilinear", align_corners=False)
            logits = model(batch)
            logits = F.interpolate(logits, size=(128, 128), mode="bilinear", align_corners=False)
            if output_channels == 3:
                probability = torch.softmax(logits, dim=1)
            else:
                probability = torch.sigmoid(logits[:, 0])
            outputs.append(probability.float().cpu().numpy())
            print(f"{label} {min(start + batch_size, len(inputs)):03d}/{len(inputs):03d}", flush=True)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def load_refiner(path: Path, in_channels: int, device: torch.device) -> tuple[torch.nn.Module, float]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = make_boundary_model(in_channels=in_channels, encoder="resnet18")
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval(), float(payload["threshold"])


def cache_contract(
    config: dict[str, Any],
    model_contract: dict[str, Any],
    patch_ids: list[int],
    profile: str,
) -> dict[str, Any]:
    model_hashes = {model["id"]: model["checkpoint_sha256"] for model in model_contract["models"]}
    payload = {
        "cache_version": 3,
        "profile": profile,
        "patch_ids": patch_ids,
        "adapter": config["direction2_adapter"],
        "decision_rule": config["viability_gate"]["decision_rule"],
        "model_hashes": model_hashes,
        "resize": {"input": [128, 128], "model": [256, 256], "mode": "bilinear_align_corners_false"},
    }
    payload["cache_key"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def cached_or_run(
    path: Path,
    cache_key: str,
    patch_ids: list[int],
    force: bool,
    callback: Callable[[], np.ndarray],
) -> np.ndarray:
    if path.is_file() and not force:
        with np.load(path) as archive:
            actual_key = str(archive["cache_key"].item())
            actual_ids = archive["patch_ids"].astype(int).tolist()
            if actual_key != cache_key or actual_ids != patch_ids:
                raise RuntimeError(f"Stale cache requires --force: {path}")
            probabilities = archive["probabilities"]
            if probabilities.dtype != np.float32:
                raise RuntimeError(f"Lossy cache requires --force: {path}")
            return probabilities
    probabilities = callback()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cache_key=np.asarray(cache_key),
        patch_ids=np.asarray(patch_ids, dtype=np.int32),
        probabilities=probabilities.astype(np.float32),
    )
    return probabilities


def verify_model_contract(model_contract: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for model in model_contract["models"]:
        path = PROJECT_ROOT / model["checkpoint"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != model["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch: {model['id']}")
        paths[model["id"]] = path
    return paths


def evaluate_conditions(
    records: list[dict[str, Any]],
    teacher: np.ndarray,
    single_boundary: np.ndarray,
    two_boundary: np.ndarray,
    single_threshold: float,
    two_threshold: float,
    match_iou: float,
    example_patch_ids: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    metrics_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    example_maps: dict[int, dict[str, np.ndarray]] = {}
    for index, record in enumerate(records):
        probability_by_condition = {
            CONDITIONS[0]: teacher[index],
            CONDITIONS[1]: fuse_teacher_and_boundary(teacher[index], single_boundary[index], single_threshold),
            CONDITIONS[2]: fuse_teacher_and_boundary(teacher[index], two_boundary[index], two_threshold),
        }
        reference_semantic = record["reference_semantic"]
        valid = reference_semantic != 3
        truth_boundary = reference_semantic == 2
        if record["patch_id"] in example_patch_ids:
            example_maps[record["patch_id"]] = {"reference": record["reference_instances"]}
        for condition, probabilities in probability_by_condition.items():
            predicted_semantic = np.argmax(probabilities, axis=0).astype(np.uint8)
            evaluation_semantic = predicted_semantic.copy()
            evaluation_semantic[~valid] = 0
            predicted_instances = semantic_to_instances(evaluation_semantic, minimum_area_pixels=4)
            matches, object_summary = instance_match_records(
                record["reference_instances"],
                predicted_instances,
                record["crop_semantic"],
                match_iou=match_iou,
            )
            row: dict[str, Any] = {
                "condition": condition,
                "patch_id": record["patch_id"],
                "fold": record["fold"],
                "tile": record["tile"],
                "valid_pixels": int(valid.sum()),
                **object_summary,
            }
            for tolerance in (0, 1, 2):
                values = boundary_metrics(
                    truth_boundary,
                    predicted_semantic == 2,
                    valid,
                    tolerance_pixels=tolerance,
                )
                row.update({f"boundary_{key}_tol{tolerance}": value for key, value in values.items()})
            metrics_rows.append(row)
            for match in matches:
                match_rows.append(
                    {
                        "condition": condition,
                        "patch_id": record["patch_id"],
                        "fold": record["fold"],
                        "tile": record["tile"],
                        **match,
                    }
                )
            if record["patch_id"] in example_patch_ids:
                example_maps[record["patch_id"]][condition] = predicted_instances
        print(f"evaluate {index + 1:03d}/{len(records):03d} patch={record['patch_id']}", flush=True)
    return pd.DataFrame(metrics_rows), pd.DataFrame(match_rows), example_maps


def metric_summary(metrics: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    bootstrap_metrics = (
        "boundary_f1_tol0",
        "boundary_f1_tol1",
        "boundary_f1_tol2",
        "object_f1",
        "mean_matched_iou",
    )
    rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(CONDITIONS):
        patch = metrics.loc[metrics["condition"] == condition]
        parcels = matches.loc[matches["condition"] == condition]
        matched = parcels["matched"].astype(bool)
        fold_counts = parcels.loc[matched].groupby("fold").size().reindex(range(1, 6), fill_value=0)
        row: dict[str, Any] = {
            "condition": condition,
            "patches": len(patch),
            "reference_parcels": len(parcels),
            "predicted_parcels": int(patch["predicted_objects"].sum()),
            "matched_reference_parcels": int(matched.sum()),
            "reference_match_rate": float(matched.mean()),
            "patches_with_match": int(patch.loc[patch["matched_objects"] > 0, "patch_id"].nunique()),
            "minimum_matches_in_any_fold": int(fold_counts.min()),
            "crop_classes_with_match": int(parcels.loc[matched, "crop_class"].nunique()),
        }
        aggregate_precision = row["matched_reference_parcels"] / row["predicted_parcels"] if row["predicted_parcels"] else 0.0
        aggregate_recall = row["reference_match_rate"]
        row["aggregate_object_precision"] = aggregate_precision
        row["aggregate_object_recall"] = aggregate_recall
        row["aggregate_object_f1"] = (
            2 * aggregate_precision * aggregate_recall / (aggregate_precision + aggregate_recall)
            if aggregate_precision + aggregate_recall
            else 0.0
        )
        for metric_index, name in enumerate(bootstrap_metrics):
            ci = bootstrap_mean_ci(patch[name], 2000, SEED + 100 * condition_index + metric_index)
            row[f"{name}_mean"] = ci["mean"]
            row[f"{name}_ci_low"] = ci["ci_low"]
            row[f"{name}_ci_high"] = ci["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def add_area_bins(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    first = matches.loc[matches["condition"] == CONDITIONS[0], ["patch_id", "reference_instance_id", "reference_area_pixels"]]
    quantiles = [float(value) for value in first["reference_area_pixels"].quantile([0, 0.25, 0.5, 0.75, 1]).tolist()]
    edges = np.asarray(quantiles, dtype=float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    labels = ["Q1_smallest", "Q2", "Q3", "Q4_largest"]
    matches = matches.copy()
    matches["area_bin"] = pd.cut(matches["reference_area_pixels"], bins=edges, labels=labels, include_lowest=True)
    failures = (
        matches.assign(failed=~matches["matched"].astype(bool))
        .groupby(["condition", "area_bin"], observed=True)
        .agg(reference_parcels=("matched", "size"), matched_parcels=("matched", "sum"), failure_rate=("failed", "mean"))
        .reset_index()
    )
    return matches, failures, quantiles


def gate_decision(
    profile: str,
    summary: pd.DataFrame,
    matches: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    rule = config["viability_gate"]["decision_rule"]
    matched_sets: dict[str, set[tuple[int, int]]] = {}
    for condition in CONDITIONS:
        subset = matches.loc[(matches["condition"] == condition) & matches["matched"].astype(bool)]
        matched_sets[condition] = set(zip(subset["patch_id"].astype(int), subset["reference_instance_id"].astype(int)))
    common = set.intersection(*(matched_sets[condition] for condition in CONDITIONS))
    first = matches.loc[matches["condition"] == CONDITIONS[0]].copy()
    first["key"] = list(zip(first["patch_id"].astype(int), first["reference_instance_id"].astype(int)))
    common_rows = first.loc[first["key"].isin(common)]
    class_counts = common_rows.groupby("crop_class").size().sort_values(ascending=False)
    fold_counts = common_rows.groupby("fold").size().reindex(range(1, 6), fill_value=0)
    classes_with_ten = int((class_counts >= 10).sum())

    condition_checks: dict[str, Any] = {}
    for condition in CONDITIONS:
        row = summary.loc[summary["condition"] == condition].iloc[0]
        values = {
            "matched_reference_parcels": int(row["matched_reference_parcels"]),
            "reference_match_rate": float(row["reference_match_rate"]),
            "patches_with_match": int(row["patches_with_match"]),
            "minimum_matches_in_any_fold": int(row["minimum_matches_in_any_fold"]),
        }
        checks = {
            "matched_parcels": values["matched_reference_parcels"] >= rule["minimum_matched_reference_parcels_per_condition"],
            "match_rate": values["reference_match_rate"] >= rule["minimum_reference_match_rate_per_condition"],
            "patch_coverage": values["patches_with_match"] >= rule["minimum_patches_with_match_per_condition"],
            "fold_coverage": values["minimum_matches_in_any_fold"] >= rule["minimum_matches_per_fold_per_condition"],
        }
        condition_checks[condition] = {"values": values, "checks": checks, "passed": all(checks.values())}

    common_checks = {
        "common_reference_parcels": len(common) >= rule["minimum_common_reference_parcels_all_conditions"],
        "crop_class_coverage": classes_with_ten >= rule["minimum_crop_classes_with_at_least_ten_common_matches"],
    }
    passed = profile == "full" and all(item["passed"] for item in condition_checks.values()) and all(common_checks.values())
    return {
        "gate_version": 1,
        "profile": profile,
        "status": "direct_path_authorized" if passed else ("fallback_required" if profile == "full" else "diagnostic_only"),
        "passed": passed,
        "decision_rule": rule,
        "condition_checks": condition_checks,
        "common_support": {
            "reference_parcels_all_conditions": len(common),
            "fraction_of_reference_parcels": float(len(common) / len(first)) if len(first) else 0.0,
            "fold_counts": {str(int(key)): int(value) for key, value in fold_counts.items()},
            "crop_class_counts": {str(int(key)): int(value) for key, value in class_counts.items()},
            "crop_classes_with_at_least_ten_matches": classes_with_ten,
            "checks": common_checks,
        },
        "next_path": "download_full_pastis_r" if passed else config["viability_gate"]["fallback"],
    }


def render_examples(
    records: list[dict[str, Any]],
    example_maps: dict[int, dict[str, np.ndarray]],
    output: Path,
) -> None:
    selected = [record for record in records if record["patch_id"] in example_maps]
    figure, axes = plt.subplots(len(selected), 5, figsize=(15, 3.1 * len(selected)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    titles = ["Selected S2 RGB", "Reference", "FTW teacher", "Teacher + 1 date", "Teacher + 2 dates"]
    for row_index, record in enumerate(selected):
        rgb = np.moveaxis(record["single"][:3], 0, -1) / (5000.0 / 3000.0)
        axes[row_index, 0].imshow(np.clip(rgb, 0, 1))
        maps = example_maps[record["patch_id"]]
        for column, name in enumerate(("reference", *CONDITIONS), start=1):
            axes[row_index, column].imshow(maps[name], cmap="nipy_spectral", interpolation="nearest")
        for column, title in enumerate(titles):
            axes[row_index, column].set_title(title if row_index == 0 else "")
            axes[row_index, column].axis("off")
        axes[row_index, 0].set_ylabel(f"patch {record['patch_id']}\nfold {record['fold']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def render_summary(summary: pd.DataFrame, output: Path) -> None:
    labels = ["Teacher", "+ 1 date", "+ 2 dates"]
    x = np.arange(len(summary))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].bar(x, summary["reference_match_rate"], color=["#4c78a8", "#f58518", "#54a24b"])
    axes[0].set_title("Reference parcel match rate (IoU ≥ 0.5)")
    axes[0].set_ylim(0, max(0.05, float(summary["reference_match_rate"].max()) * 1.15))
    axes[1].bar(x, summary["boundary_f1_tol1_mean"], color=["#4c78a8", "#f58518", "#54a24b"])
    axes[1].set_title("Mean boundary F1 (1-pixel tolerance)")
    axes[1].set_ylim(0, max(0.05, float(summary["boundary_f1_tol1_mean"].max()) * 1.15))
    for axis in axes:
        axis.set_xticks(x, labels, rotation=15, ha="right")
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(path: Path, profile: str, summary: pd.DataFrame, decision: dict[str, Any]) -> None:
    lines = [
        "# PASTIS100 Direction 2 geometry viability gate",
        "",
        f"Profile: `{profile}`. Decision: **{decision['status']}**.",
        "",
        "| Condition | Matched parcels | Match rate | Patches with match | Min fold matches | Boundary F1 @ 1 px |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| `{row['condition']}` | {int(row['matched_reference_parcels'])} | "
            f"{row['reference_match_rate']:.3f} | {int(row['patches_with_match'])} | "
            f"{int(row['minimum_matches_in_any_fold'])} | {row['boundary_f1_tol1_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Common reference parcels matched by all conditions: "
            f"**{decision['common_support']['reference_parcels_all_conditions']}**.",
            "",
            "The temporal adapter and decision thresholds were frozen before inference. Crop labels",
            "were used only after matching to report downstream class coverage, never for date selection",
            "or model tuning.",
            "",
            f"Next path: {decision['next_path']}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_contract = json.loads(args.model_contract.read_text(encoding="utf-8"))
    paths = verify_model_contract(model_contract)
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the geometry gate")
    device = torch.device("cuda:0")
    output_dir = args.output / args.profile
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    records, temporal = load_adapted_records(
        args.data_root,
        args.profile,
        float(config["direction2_adapter"]["reflectance_divisor"]),
        config["direction2_adapter"]["temporal_quality_policy"],
    )
    patch_ids = [record["patch_id"] for record in records]
    temporal.to_csv(output_dir / "TEMPORAL_SELECTION.csv", index=False)
    cache = cache_contract(config, model_contract, patch_ids, args.profile)
    cache_dir = output_dir / "cache"
    write_json(cache_dir / "CACHE_CONTRACT.json", cache)

    teacher = load_ftw_teacher(paths[CONDITIONS[0]], device)
    teacher_probability = cached_or_run(
        cache_dir / "teacher_probabilities.npz",
        cache["cache_key"],
        patch_ids,
        args.force,
        lambda: infer_probabilities(
            teacher,
            [record["stacked"] for record in records],
            3,
            device,
            args.batch_size,
            "teacher",
        ),
    )
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    single_model, single_threshold = load_refiner(paths["rwanda_boundary_single_date"], 4, device)
    single_probability = cached_or_run(
        cache_dir / "single_boundary_probabilities.npz",
        cache["cache_key"],
        patch_ids,
        args.force,
        lambda: infer_probabilities(
            single_model,
            [record["single"] for record in records],
            1,
            device,
            args.batch_size,
            "single refiner",
        ),
    )
    del single_model
    gc.collect()
    torch.cuda.empty_cache()

    two_model, two_threshold = load_refiner(paths["rwanda_boundary_two_date"], 8, device)
    two_probability = cached_or_run(
        cache_dir / "two_boundary_probabilities.npz",
        cache["cache_key"],
        patch_ids,
        args.force,
        lambda: infer_probabilities(
            two_model,
            [record["stacked"] for record in records],
            1,
            device,
            args.batch_size,
            "two-date refiner",
        ),
    )
    del two_model
    gc.collect()
    torch.cuda.empty_cache()

    example_patch_ids = {
        min(record["patch_id"] for record in records if record["fold"] == fold)
        for fold in (1, 3, 5)
        if any(record["fold"] == fold for record in records)
    }
    metrics, matches, example_maps = evaluate_conditions(
        records,
        teacher_probability,
        single_probability,
        two_probability,
        single_threshold,
        two_threshold,
        float(config["viability_gate"]["decision_rule"]["instance_match_iou"]),
        example_patch_ids,
    )
    summary = metric_summary(metrics, matches)
    matches, area_failures, area_quantiles = add_area_bins(matches)
    decision = gate_decision(args.profile, summary, matches, config)

    metrics.to_csv(output_dir / "METRICS_PER_PATCH.csv", index=False)
    summary.to_csv(output_dir / "METRICS_SUMMARY.csv", index=False)
    matches.to_csv(output_dir / "INSTANCE_MATCHES.csv", index=False)
    area_failures.to_csv(output_dir / "AREA_STRATIFIED_FAILURES.csv", index=False)
    write_json(output_dir / "GATE_DECISION.json", decision)
    render_examples(records, example_maps, output_dir / "geometry_examples.png")
    render_summary(summary, output_dir / "gate_summary.png")
    write_report(output_dir / "GATE_REPORT.md", args.profile, summary, decision)

    artifacts = [
        "TEMPORAL_SELECTION.csv",
        "METRICS_PER_PATCH.csv",
        "METRICS_SUMMARY.csv",
        "INSTANCE_MATCHES.csv",
        "AREA_STRATIFIED_FAILURES.csv",
        "GATE_DECISION.json",
        "GATE_REPORT.md",
        "geometry_examples.png",
        "gate_summary.png",
    ]
    manifest = {
        "manifest_version": 1,
        "profile": args.profile,
        "status": "completed",
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "inputs": {
            "config": portable(args.config),
            "config_sha256": sha256_file(args.config),
            "model_contract": portable(args.model_contract),
            "model_contract_sha256": sha256_file(args.model_contract),
            "pastis_root": portable(args.data_root),
            "patches": len(records),
            "pastis_s2_band_order": list(PASTIS_S2_BANDS),
            "model_band_order": list(MODEL_BANDS),
        },
        "adapter": {
            "selection": config["direction2_adapter"]["temporal_window_policy"],
            "quality_policy": config["direction2_adapter"]["temporal_quality_policy"],
            "stacked_order": "late R,G,B,NIR then early R,G,B,NIR",
            "reflectance_divisor": config["direction2_adapter"]["reflectance_divisor"],
            "resize": "128x128 to 256x256 bilinear; logits back to 128x128 bilinear",
            "crop_labels_used_for_selection": False,
        },
        "thresholds": {
            "single_boundary": single_threshold,
            "two_boundary": two_threshold,
            "area_quantiles_pixels": area_quantiles,
        },
        "decision": decision["status"],
        "artifacts": [
            {"path": portable(output_dir / name), "sha256": sha256_file(output_dir / name)} for name in artifacts
        ],
    }
    write_json(output_dir / "RUN_MANIFEST.json", manifest)
    print(
        json.dumps(
            {
                "profile": args.profile,
                "patches": len(records),
                "decision": decision["status"],
                "common_matches": decision["common_support"]["reference_parcels_all_conditions"],
                "output": str(output_dir),
                "elapsed_seconds": manifest["runtime"]["elapsed_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
