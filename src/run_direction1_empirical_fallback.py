"""Calibrate, validate, and apply the frozen Rwanda empirical fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
_MPLCONFIG = Path(__file__).resolve().parents[1] / "notebook_outputs" / "01_direction" / ".mplconfig"
_MPLCONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIG))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from direction1_empirical_fallback import (
    AREA_STRATA,
    aggregate_evaluations,
    area_edges,
    describe_condition_tile,
    evaluate_instance_maps,
    fit_empirical_model,
    generate_perturbed_instances,
)
from direction1_geometry_gate import reference_geometry
from direction2_core import semantic_to_instances, sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_RWANDA_ROOT = PROJECT_ROOT / "data" / "direction2" / "ftw" / "rwanda"
DEFAULT_DIRECTION2_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "02_direction" / "full"
DEFAULT_PASTIS_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis100" / "PASTIS-R"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "empirical_fallback"
SEED = 20260812

SOURCE_CONDITIONS = (
    "official_ftw_ccby_zero_shot",
    "fused_teacher_plus_rwanda_boundary_single_date",
    "fused_teacher_plus_rwanda_boundary_two_date",
)
OUTPUT_CONDITIONS = {
    "official_ftw_ccby_zero_shot": "empirical_rwanda_teacher",
    "fused_teacher_plus_rwanda_boundary_single_date": "empirical_rwanda_single_date",
    "fused_teacher_plus_rwanda_boundary_two_date": "empirical_rwanda_two_date",
}
FIDELITY_METRICS = (
    "object_recall",
    "object_precision",
    "mean_matched_iou",
    "predicted_reference_count_ratio",
    "instance_boundary_f1_tol1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rwanda-root", type=Path, default=DEFAULT_RWANDA_ROOT)
    parser.add_argument("--direction2-output", type=Path, default=DEFAULT_DIRECTION2_OUTPUT)
    parser.add_argument("--pastis-root", type=Path, default=DEFAULT_PASTIS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repetitions", type=int, default=None)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def raster_band(path: Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read(1)


def load_rwanda_tiles(
    rwanda_root: Path,
    direction2_output: Path,
    expected_tiles: list[str],
) -> list[dict[str, Any]]:
    chips = gpd.read_parquet(rwanda_root / "chips_rwanda.parquet")
    discovered = sorted(chips.loc[chips["split"].eq("test"), "aoi_id"].astype(str).tolist())
    if discovered != sorted(expected_tiles):
        raise RuntimeError(f"Frozen Rwanda test tiles changed: expected {expected_tiles}, found {discovered}")
    predictions_root = direction2_output / "predictions"
    tiles: list[dict[str, Any]] = []
    for aoi_id in discovered:
        semantic = raster_band(rwanda_root / "label_masks" / "semantic_3class" / f"{aoi_id}.tif")
        reference = raster_band(rwanda_root / "label_masks" / "instance" / f"{aoi_id}.tif").astype(np.int32)
        valid = semantic != 3
        reference[(semantic != 1) | ~valid] = 0
        conditions: dict[str, np.ndarray] = {}
        for condition in SOURCE_CONDITIONS:
            predicted_semantic = raster_band(predictions_root / condition / f"{aoi_id}_semantic.tif")
            predicted = semantic_to_instances(predicted_semantic, minimum_area_pixels=4)
            predicted[~valid] = 0
            conditions[condition] = predicted
        tiles.append(
            {
                "aoi_id": aoi_id,
                "reference": reference,
                "valid": valid,
                "conditions": conditions,
            }
        )
    return tiles


def target_edges_from_tiles(tiles: list[dict[str, Any]]) -> list[float]:
    areas: list[int] = []
    for tile in tiles:
        reference = tile["reference"]
        areas.extend(int((reference == identifier).sum()) for identifier in np.unique(reference) if identifier > 0)
    return area_edges(areas)


def describe_all_conditions(tiles: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {condition: [] for condition in SOURCE_CONDITIONS}
    for tile in tiles:
        for condition in SOURCE_CONDITIONS:
            output[condition].append(
                describe_condition_tile(
                    tile["reference"],
                    tile["conditions"][condition],
                    tile["valid"],
                    tile["aoi_id"],
                )
            )
    return output


def actual_rwanda_metrics(
    tiles: list[dict[str, Any]], target_edges: list[float]
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for condition in SOURCE_CONDITIONS:
        evaluations = [
            evaluate_instance_maps(
                tile["reference"], tile["conditions"][condition], tile["valid"], target_edges
            )
            for tile in tiles
        ]
        output[condition] = aggregate_evaluations(evaluations)
    return output


def run_loto_validation(
    tiles: list[dict[str, Any]],
    descriptions: dict[str, list[dict[str, Any]]],
    target_edges: list[float],
    repetitions: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for repetition in range(repetitions):
        evaluations: dict[str, list[dict[str, Any]]] = {condition: [] for condition in SOURCE_CONDITIONS}
        for heldout_index, tile in enumerate(tiles):
            for condition in SOURCE_CONDITIONS:
                training = [
                    description
                    for index, description in enumerate(descriptions[condition])
                    if index != heldout_index
                ]
                model = fit_empirical_model(training, condition)
                predicted, _ = generate_perturbed_instances(
                    tile["reference"],
                    tile["valid"],
                    model,
                    target_edges,
                    seed=SEED + repetition,
                    target_key=f"rwanda_loto_{tile['aoi_id']}",
                )
                evaluations[condition].append(
                    evaluate_instance_maps(tile["reference"], predicted, tile["valid"], target_edges)
                )
        for condition in SOURCE_CONDITIONS:
            aggregate = aggregate_evaluations(evaluations[condition])
            row = {
                "repetition": repetition,
                "source_condition": condition,
                **{metric: aggregate[metric] for metric in FIDELITY_METRICS},
            }
            row.update(
                {
                    f"object_recall_{label}": aggregate["area_strata"][label]["object_recall"]
                    for label in AREA_STRATA
                }
            )
            rows.append(row)
        print(f"LOTO repetition {repetition + 1:02d}/{repetitions:02d}", flush=True)
    return pd.DataFrame(rows)


def fidelity_decision(
    config: dict[str, Any],
    models: dict[str, dict[str, Any]],
    actual: dict[str, dict[str, Any]],
    simulations: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    protocol = config["viability_gate"]["fallback_protocol"]
    rule = protocol["fidelity_rule"]
    thresholds = rule["maximum_absolute_error"]
    support_checks = {
        "calibration_tiles": len(protocol["calibration_tiles"]) >= int(rule["minimum_calibration_tiles"]),
        "reference_objects": min(model["support"]["reference_objects"] for model in models.values())
        >= int(rule["minimum_reference_objects"]),
        "matched_objects_per_condition": min(model["support"]["matched_objects"] for model in models.values())
        >= int(rule["minimum_matched_objects_per_condition"]),
        "reference_objects_per_area_stratum": min(
            value for model in models.values() for value in model["support"]["reference_objects_per_stratum"]
        )
        >= int(rule["minimum_reference_objects_per_area_stratum"]),
    }
    rows: list[dict[str, Any]] = []
    condition_checks: dict[str, Any] = {}
    for condition in SOURCE_CONDITIONS:
        subset = simulations.loc[simulations["source_condition"].eq(condition)]
        checks: dict[str, bool] = {}
        for metric in FIDELITY_METRICS:
            values = subset[metric].astype(float).to_numpy()
            empirical = float(actual[condition][metric])
            simulated = float(np.mean(values))
            absolute_error = abs(simulated - empirical)
            threshold = float(thresholds[metric])
            passed = absolute_error <= threshold
            checks[metric] = passed
            rows.append(
                {
                    "source_condition": condition,
                    "metric": metric,
                    "empirical": empirical,
                    "simulation_mean": simulated,
                    "simulation_p025": float(np.quantile(values, 0.025)),
                    "simulation_p975": float(np.quantile(values, 0.975)),
                    "absolute_error": absolute_error,
                    "threshold": threshold,
                    "passed": passed,
                }
            )
        area_errors: dict[str, float] = {}
        for label in AREA_STRATA:
            metric = f"object_recall_{label}"
            values = subset[metric].astype(float).to_numpy()
            empirical = float(actual[condition]["area_strata"][label]["object_recall"])
            simulated = float(np.mean(values))
            absolute_error = abs(simulated - empirical)
            area_errors[label] = absolute_error
            rows.append(
                {
                    "source_condition": condition,
                    "metric": metric,
                    "empirical": empirical,
                    "simulation_mean": simulated,
                    "simulation_p025": float(np.quantile(values, 0.025)),
                    "simulation_p975": float(np.quantile(values, 0.975)),
                    "absolute_error": absolute_error,
                    "threshold": float(thresholds["area_stratum_recall"]),
                    "passed": absolute_error <= float(thresholds["area_stratum_recall"]),
                }
            )
        checks["area_stratum_recall"] = max(area_errors.values()) <= float(
            thresholds["area_stratum_recall"]
        )
        condition_checks[condition] = {
            "checks": checks,
            "passed": all(checks.values()),
            "maximum_area_stratum_recall_error": max(area_errors.values()),
        }
    passed = all(support_checks.values()) and all(item["passed"] for item in condition_checks.values())
    decision = {
        "gate_version": 1,
        "status": "fidelity_passed" if passed else "fidelity_failed",
        "passed": passed,
        "support_checks": support_checks,
        "condition_checks": condition_checks,
        "rule": rule,
    }
    return decision, pd.DataFrame(rows)


def selected_pastis_metadata(metadata: gpd.GeoDataFrame, profile: str) -> gpd.GeoDataFrame:
    ordered = metadata.sort_values(["Fold", "ID_PATCH"]).reset_index(drop=True)
    if profile == "smoke":
        return ordered.groupby("Fold", sort=True, as_index=False).head(1).reset_index(drop=True)
    return ordered


def load_pastis_records(root: Path, profile: str) -> list[dict[str, Any]]:
    metadata = selected_pastis_metadata(gpd.read_file(root / "metadata.geojson"), profile)
    records: list[dict[str, Any]] = []
    for _, row in metadata.iterrows():
        patch_id = int(row["ID_PATCH"])
        crop_semantic = np.load(root / "ANNOTATIONS" / f"TARGET_{patch_id}.npy")[0].astype(np.uint8)
        raw_instance = np.load(root / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy").astype(np.int32)
        reference, geometry = reference_geometry(raw_instance, crop_semantic)
        records.append(
            {
                "patch_id": patch_id,
                "fold": int(row["Fold"]),
                "tile": str(row["TILE"]),
                "crop_semantic": crop_semantic,
                "reference": reference,
                "valid": geometry != 3,
            }
        )
    return records


def pastis_area_edges(records: list[dict[str, Any]]) -> list[float]:
    areas = [
        int((record["reference"] == identifier).sum())
        for record in records
        for identifier in np.unique(record["reference"])
        if identifier > 0
    ]
    return area_edges(areas)


def crop_class_for_instance(reference: np.ndarray, crop_semantic: np.ndarray, identifier: int) -> int | None:
    values, counts = np.unique(crop_semantic[reference == identifier], return_counts=True)
    keep = (values > 0) & (values < 19)
    values = values[keep]
    counts = counts[keep]
    return int(values[np.argmax(counts)]) if len(values) else None


def apply_to_pastis(
    records: list[dict[str, Any]],
    models: dict[str, dict[str, Any]],
    target_edges: list[float],
    output: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    for position, record in enumerate(records):
        classes = {
            int(identifier): crop_class_for_instance(
                record["reference"], record["crop_semantic"], int(identifier)
            )
            for identifier in np.unique(record["reference"])
            if identifier > 0
        }
        for source_condition in SOURCE_CONDITIONS:
            output_condition = OUTPUT_CONDITIONS[source_condition]
            predicted, generation = generate_perturbed_instances(
                record["reference"],
                record["valid"],
                models[source_condition],
                target_edges,
                seed=SEED,
                target_key=f"pastis_{record['patch_id']}",
            )
            prediction_dir = output / "predictions" / output_condition
            prediction_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(prediction_dir / f"{record['patch_id']}_instances.npz", instances=predicted)
            evaluation = evaluate_instance_maps(
                record["reference"], predicted, record["valid"], target_edges
            )
            metric_rows.append(
                {
                    "condition": output_condition,
                    "source_condition": source_condition,
                    "patch_id": record["patch_id"],
                    "fold": record["fold"],
                    "tile": record["tile"],
                    **{
                        key: value
                        for key, value in evaluation.items()
                        if key not in {"area_strata", "match_records"}
                    },
                }
            )
            generation_rows.append(
                {
                    "condition": output_condition,
                    "source_condition": source_condition,
                    "patch_id": record["patch_id"],
                    "fold": record["fold"],
                    "tile": record["tile"],
                    **generation,
                }
            )
            for recipe in evaluation["match_records"]:
                reference_id = int(recipe["source_reference_id"])
                match_rows.append(
                    {
                        "condition": output_condition,
                        "source_condition": source_condition,
                        "patch_id": record["patch_id"],
                        "fold": record["fold"],
                        "tile": record["tile"],
                        "reference_instance_id": reference_id,
                        "reference_area_pixels": int(recipe["reference_area"]),
                        "crop_class": classes[reference_id],
                        "assigned_iou": float(recipe["iou"]),
                        "matched": bool(recipe["matched"]),
                    }
                )
        print(f"PASTIS {position + 1:03d}/{len(records):03d} patch={record['patch_id']}", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(match_rows), pd.DataFrame(generation_rows)


def pastis_summary(metrics: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in OUTPUT_CONDITIONS.values():
        metric_subset = metrics.loc[metrics["condition"].eq(condition)]
        match_subset = matches.loc[matches["condition"].eq(condition)]
        matched = match_subset["matched"].astype(bool)
        fold_counts = (
            match_subset.loc[matched].groupby("fold").size().reindex(range(1, 6), fill_value=0)
        )
        rows.append(
            {
                "condition": condition,
                "reference_parcels": int(len(match_subset)),
                "matched_reference_parcels": int(matched.sum()),
                "reference_match_rate": float(matched.mean()),
                "patches_with_match": int(match_subset.loc[matched, "patch_id"].nunique()),
                "minimum_matches_in_any_fold": int(fold_counts.min()),
                "predicted_objects": int(metric_subset["predicted_objects"].sum()),
                "object_precision_micro": float(
                    metric_subset["matched_objects"].sum() / metric_subset["predicted_objects"].sum()
                ),
                "mean_matched_iou": float(
                    metric_subset["matched_iou_sum"].sum() / metric_subset["matched_objects"].sum()
                ),
                "instance_boundary_f1_tol1_mean": float(
                    metric_subset["instance_boundary_f1_tol1"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def pastis_support_decision(
    config: dict[str, Any], summary: pd.DataFrame, matches: pd.DataFrame, profile: str
) -> dict[str, Any]:
    rule = config["viability_gate"]["fallback_protocol"]["pastis100_support_rule"]
    condition_checks: dict[str, Any] = {}
    matched_sets: dict[str, set[tuple[int, int]]] = {}
    for condition in OUTPUT_CONDITIONS.values():
        row = summary.loc[summary["condition"].eq(condition)].iloc[0]
        subset = matches.loc[matches["condition"].eq(condition)]
        selected = subset.loc[subset["matched"].astype(bool)]
        matched_sets[condition] = set(
            zip(selected["patch_id"].astype(int), selected["reference_instance_id"].astype(int))
        )
        checks = {
            "matched_parcels": int(row["matched_reference_parcels"])
            >= int(rule["minimum_matched_reference_parcels_per_condition"]),
            "match_rate": float(row["reference_match_rate"])
            >= float(rule["minimum_reference_match_rate_per_condition"]),
            "patch_coverage": int(row["patches_with_match"])
            >= int(rule["minimum_patches_with_match_per_condition"]),
            "fold_coverage": int(row["minimum_matches_in_any_fold"])
            >= int(rule["minimum_matches_per_fold_per_condition"]),
        }
        condition_checks[condition] = {"checks": checks, "passed": all(checks.values())}
    common = set.intersection(*(matched_sets[condition] for condition in OUTPUT_CONDITIONS.values()))
    first = matches.loc[matches["condition"].eq(next(iter(OUTPUT_CONDITIONS.values())))].copy()
    first["key"] = list(
        zip(first["patch_id"].astype(int), first["reference_instance_id"].astype(int))
    )
    class_counts = first.loc[first["key"].isin(common)].groupby("crop_class").size()
    common_checks = {
        "common_reference_parcels": len(common)
        >= int(rule["minimum_common_reference_parcels_all_conditions"]),
        "crop_class_coverage": int((class_counts >= 10).sum())
        >= int(rule["minimum_crop_classes_with_at_least_ten_common_matches"]),
    }
    passed = profile == "full" and all(
        item["passed"] for item in condition_checks.values()
    ) and all(common_checks.values())
    return {
        "gate_version": 1,
        "profile": profile,
        "status": "pastis100_support_passed" if passed else "pastis100_support_failed",
        "passed": passed,
        "condition_checks": condition_checks,
        "common_support": {
            "reference_parcels": len(common),
            "crop_class_counts": {str(int(key)): int(value) for key, value in class_counts.items()},
            "crop_classes_with_at_least_ten_matches": int((class_counts >= 10).sum()),
            "checks": common_checks,
        },
        "rule": rule,
    }


def render_validation(fidelity_rows: pd.DataFrame, output: Path) -> None:
    selected = fidelity_rows.loc[fidelity_rows["metric"].isin(FIDELITY_METRICS)].copy()
    labels = {
        "object_recall": "Recall",
        "object_precision": "Precision",
        "mean_matched_iou": "Matched IoU",
        "predicted_reference_count_ratio": "Count ratio",
        "instance_boundary_f1_tol1": "Boundary F1",
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for axis, condition in zip(axes, SOURCE_CONDITIONS, strict=True):
        subset = selected.loc[selected["source_condition"].eq(condition)]
        x = np.arange(len(subset))
        axis.scatter(x - 0.08, subset["empirical"], color="#1f77b4", label="Rwanda observed")
        axis.scatter(x + 0.08, subset["simulation_mean"], color="#ff7f0e", label="LOTO simulation")
        axis.vlines(x + 0.08, subset["simulation_p025"], subset["simulation_p975"], color="#ff7f0e")
        axis.set_xticks(x, [labels[value] for value in subset["metric"]], rotation=30, ha="right")
        axis.set_title(OUTPUT_CONDITIONS[condition].replace("empirical_rwanda_", ""))
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(
    path: Path,
    fidelity_decision_payload: dict[str, Any],
    fidelity_rows: pd.DataFrame,
    pastis_summary_frame: pd.DataFrame,
    pastis_decision: dict[str, Any],
    final_decision: dict[str, Any],
) -> None:
    lines = [
        "# Direction 1 empirical geometry fallback",
        "",
        f"Final decision: **{final_decision['status']}**.",
        "",
        "This is a labelled empirical simulation calibrated on the seven frozen Rwanda test tiles.",
        "It is not direct neural inference on PASTIS. Crop labels were excluded from calibration,",
        "perturbation, and Rwanda fidelity validation.",
        "",
        "## Leave-one-tile-out fidelity",
        "",
        f"Decision: **{fidelity_decision_payload['status']}**.",
        "",
        "| Condition | Metric | Rwanda | LOTO mean | Abs. error | Limit | Pass |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for _, row in fidelity_rows.iterrows():
        lines.append(
            f"| `{row['source_condition']}` | `{row['metric']}` | {row['empirical']:.3f} | "
            f"{row['simulation_mean']:.3f} | {row['absolute_error']:.3f} | "
            f"{row['threshold']:.3f} | {'yes' if row['passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## PASTIS100 support",
            "",
            f"Decision: **{pastis_decision['status']}**.",
            "",
            "| Empirical condition | Matched | Match rate | Patches | Min fold | Precision | IoU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in pastis_summary_frame.iterrows():
        lines.append(
            f"| `{row['condition']}` | {int(row['matched_reference_parcels'])} | "
            f"{row['reference_match_rate']:.3f} | {int(row['patches_with_match'])} | "
            f"{int(row['minimum_matches_in_any_fold'])} | {row['object_precision_micro']:.3f} | "
            f"{row['mean_matched_iou']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Common matched reference parcels: **{pastis_decision['common_support']['reference_parcels']}**; "
            f"crop classes with at least ten: "
            f"**{pastis_decision['common_support']['crop_classes_with_at_least_ten_matches']}**.",
            "",
            "The full PASTIS-R download is authorized only when both the Rwanda fidelity gate and",
            "the PASTIS100 support gate pass.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def artifact_manifest(
    paths: list[Path], input_paths: list[Path], profile: str
) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "profile": profile,
        "seed": SEED,
        "python": sys.version,
        "platform": platform.platform(),
        "inputs": [
            {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in input_paths
        ],
        "artifacts": [
            {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in paths
        ],
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocol = config["viability_gate"]["fallback_protocol"]
    repetitions = args.repetitions or int(protocol["calibration_policy"]["deterministic_repetitions"])
    if args.profile == "smoke" and args.repetitions is None:
        repetitions = 2
    output = args.output / args.profile
    output.mkdir(parents=True, exist_ok=True)

    tiles = load_rwanda_tiles(
        args.rwanda_root, args.direction2_output, protocol["calibration_tiles"]
    )
    rwanda_edges = target_edges_from_tiles(tiles)
    descriptions = describe_all_conditions(tiles)
    models = {
        condition: fit_empirical_model(descriptions[condition], condition)
        for condition in SOURCE_CONDITIONS
    }
    actual = actual_rwanda_metrics(tiles, rwanda_edges)
    simulations = run_loto_validation(tiles, descriptions, rwanda_edges, repetitions)
    simulations.to_csv(output / "RWANDA_LOTO_REPETITIONS.csv", index=False)
    fidelity, fidelity_rows = fidelity_decision(config, models, actual, simulations)
    fidelity_rows.to_csv(output / "RWANDA_FIDELITY_METRICS.csv", index=False)
    write_json(output / "RWANDA_EMPIRICAL_MODELS.json", models)
    write_json(output / "RWANDA_ACTUAL_METRICS.json", actual)
    write_json(output / "RWANDA_FIDELITY_DECISION.json", fidelity)
    render_validation(fidelity_rows, output / "figures" / "rwanda_loto_fidelity.png")

    pastis_records = load_pastis_records(args.pastis_root, args.profile)
    target_edges = pastis_area_edges(pastis_records)
    metrics, matches, generations = apply_to_pastis(pastis_records, models, target_edges, output)
    metrics.to_csv(output / "PASTIS100_METRICS_PER_PATCH.csv", index=False)
    matches.to_csv(output / "PASTIS100_INSTANCE_MATCHES.csv", index=False)
    generations.to_csv(output / "PASTIS100_GENERATION_SUMMARY.csv", index=False)
    summary = pastis_summary(metrics, matches)
    summary.to_csv(output / "PASTIS100_METRICS_SUMMARY.csv", index=False)
    pastis_gate = pastis_support_decision(config, summary, matches, args.profile)
    write_json(output / "PASTIS100_SUPPORT_DECISION.json", pastis_gate)

    passed = fidelity["passed"] and pastis_gate["passed"]
    final = {
        "decision_version": 1,
        "profile": args.profile,
        "status": "fallback_authorized_for_primary_experiment" if passed else "fallback_not_authorized",
        "passed": passed,
        "rwanda_fidelity_status": fidelity["status"],
        "pastis100_support_status": pastis_gate["status"],
        "next_path": "download_full_pastis_r" if passed else "revise_or_abandon_empirical_fallback",
        "labelling": protocol["labelling_policy"],
    }
    write_json(output / "FALLBACK_DECISION.json", final)
    report = PROJECT_ROOT / "reports" / "DIRECTION1_EMPIRICAL_FALLBACK_REPORT.md"
    write_report(report, fidelity, fidelity_rows, summary, pastis_gate, final)

    artifact_paths = [
        output / "RWANDA_LOTO_REPETITIONS.csv",
        output / "RWANDA_FIDELITY_METRICS.csv",
        output / "RWANDA_EMPIRICAL_MODELS.json",
        output / "RWANDA_ACTUAL_METRICS.json",
        output / "RWANDA_FIDELITY_DECISION.json",
        output / "figures" / "rwanda_loto_fidelity.png",
        output / "PASTIS100_METRICS_PER_PATCH.csv",
        output / "PASTIS100_INSTANCE_MATCHES.csv",
        output / "PASTIS100_GENERATION_SUMMARY.csv",
        output / "PASTIS100_METRICS_SUMMARY.csv",
        output / "PASTIS100_SUPPORT_DECISION.json",
        output / "FALLBACK_DECISION.json",
        report,
    ]
    artifact_paths.extend(sorted((output / "predictions").rglob("*.npz")))
    input_paths = [
        args.config,
        Path(__file__),
        Path(__file__).with_name("direction1_empirical_fallback.py"),
        args.rwanda_root / "chips_rwanda.parquet",
        args.direction2_output / "RUN_MANIFEST.json",
        PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "PASTIS100_AUDIT.json",
    ]
    write_json(
        output / "RUN_MANIFEST.json",
        artifact_manifest(artifact_paths, input_paths, args.profile),
    )
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
