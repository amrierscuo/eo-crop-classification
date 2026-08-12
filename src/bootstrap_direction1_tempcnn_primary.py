"""Run the frozen paired cluster bootstrap for the TempCNN primary result."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from direction1_paired_bootstrap import (
    comparison_summary,
    factorize_units,
    macro_f1_from_counts,
    unit_class_counts,
)
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_tempcnn_bootstrap_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_bootstrap"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"TempCNN bootstrap input contract failed: {path}")


def score_table_for_split(
    predictions: pd.DataFrame,
    support: pd.DataFrame,
    split_id: str,
    unit_column: str,
    geometries: list[str],
    grids: list[str],
    views: list[str],
    repetitions: int,
    seed: int,
) -> tuple[
    dict[tuple[str, str, str], np.ndarray],
    dict[tuple[str, str, str], float],
    dict[str, Any],
]:
    subset = predictions.loc[predictions["split_regime"].eq(split_id)].copy()
    sample_truth = (
        subset[["sample_index", "sample_id", "crop_class"]]
        .drop_duplicates("sample_index")
        .sort_values("sample_index")
    )
    units = support[["sample_id", unit_column]].copy()
    units["sample_id"] = units["sample_id"].astype(str)
    sample_truth["sample_id"] = sample_truth["sample_id"].astype(str)
    sample_truth = sample_truth.merge(units, on="sample_id", how="left", validate="one_to_one")
    if sample_truth[unit_column].isna().any():
        raise RuntimeError(f"Missing bootstrap units for {split_id}")
    unit_codes, unit_names = factorize_units(sample_truth[unit_column])
    unit_count = len(unit_names)
    y_true = sample_truth["crop_class"].to_numpy(dtype=np.int16)
    true_counts, _, _ = unit_class_counts(unit_codes, y_true, y_true, unit_count)
    cells = [
        (grid, view, geometry)
        for grid in grids
        for view in views
        for geometry in geometries
    ]
    packed = [true_counts]
    point_scores: dict[tuple[str, str, str], float] = {}
    expected_index = sample_truth["sample_index"].to_numpy()
    for cell in cells:
        cell_frame = subset.loc[
            subset["grid_condition"].eq(cell[0])
            & subset["view"].eq(cell[1])
            & subset["geometry_condition"].eq(cell[2]),
            ["sample_index", "prediction"],
        ].sort_values("sample_index")
        if not np.array_equal(cell_frame["sample_index"].to_numpy(), expected_index):
            raise RuntimeError(f"Prediction/sample pairing differs: {split_id}/{cell}")
        _, predicted_counts, true_positive_counts = unit_class_counts(
            unit_codes,
            y_true,
            cell_frame["prediction"].to_numpy(dtype=np.int16),
            unit_count,
        )
        packed.extend([predicted_counts, true_positive_counts])
        point_scores[cell] = float(
            macro_f1_from_counts(
                true_counts.sum(axis=0),
                predicted_counts.sum(axis=0),
                true_positive_counts.sum(axis=0),
            )
        )

    packed_matrix = np.concatenate(packed, axis=1).astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        unit_count,
        np.full(unit_count, 1.0 / unit_count),
        size=repetitions,
    ).astype(np.float32)
    bootstrapped = weights @ packed_matrix
    true_bootstrap = bootstrapped[:, :18]
    scores: dict[tuple[str, str, str], np.ndarray] = {}
    offset = 18
    for cell in cells:
        scores[cell] = macro_f1_from_counts(
            true_bootstrap,
            bootstrapped[:, offset : offset + 18],
            bootstrapped[:, offset + 18 : offset + 36],
        )
        offset += 36
    return scores, point_scores, {
        "split_regime": split_id,
        "unit_column": unit_column,
        "units": unit_count,
        "samples": len(sample_truth),
        "repetitions": repetitions,
        "seed": seed,
        "shared_resampling_across_all_cells": True,
        "cell_count": len(cells),
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    repetitions = int(config["repetitions"])
    if repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive")
    primary_config_path = PROJECT_ROOT / config["primary_config"]["path"]
    verify(primary_config_path, config["primary_config"]["sha256"])
    primary_config = json.loads(primary_config_path.read_text(encoding="utf-8"))
    primary_root = PROJECT_ROOT / config["primary_run"]["root"]
    manifest_path = primary_root / "RUN_MANIFEST.json"
    decision_path = primary_root / "TEMPCNN_PRIMARY_DECISION.json"
    audit_path = primary_root / "TEMPCNN_PRIMARY_AUDIT.json"
    verify(manifest_path, config["primary_run"]["manifest_sha256"])
    verify(decision_path, config["primary_run"]["decision_sha256"])
    verify(audit_path, config["primary_run"]["audit_sha256"])
    if json.loads(decision_path.read_text(encoding="utf-8")).get("status") != "tempcnn_primary_complete":
        raise RuntimeError("Completed TempCNN primary decision is required")
    if json.loads(audit_path.read_text(encoding="utf-8")).get("status") != "verified":
        raise RuntimeError("Verified TempCNN primary audit is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    predictions_path = primary_root / "TEMPCNN_OOF_PREDICTIONS.csv.gz"
    manifest_artifacts = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    if manifest_artifacts.get(portable(predictions_path)) != sha256_file(predictions_path):
        raise RuntimeError("TempCNN OOF predictions differ from the frozen primary manifest")
    support_path = PROJECT_ROOT / config["classification_support"]["path"]
    verify(support_path, config["classification_support"]["sha256"])

    predictions = pd.read_csv(predictions_path)
    predictions["sample_id"] = predictions["sample_id"].astype(str)
    support = pd.read_csv(support_path)
    support["sample_id"] = support["sample_id"].astype(str)
    geometries = list(primary_config["evaluation_geometries"])
    grids = list(primary_config["grid_conditions"])
    views = list(primary_config["views"])
    unit_columns = dict(config["bootstrap_units"])
    comparison_rows: list[dict[str, Any]] = []
    distribution_names: list[str] = []
    distribution_values: list[np.ndarray] = []
    split_audits: dict[str, Any] = {}
    base_seed = int(config["seed"])

    for split_index, split in enumerate(primary_config["split_regimes"]):
        split_id = str(split["id"])
        scores, points, split_audit = score_table_for_split(
            predictions,
            support,
            split_id,
            unit_columns[split_id],
            geometries,
            grids,
            views,
            repetitions,
            base_seed + 10000 * (split_index + 1),
        )
        split_audits[split_id] = split_audit

        def add_comparison(
            factor: str,
            reference_cell: tuple[str, str, str],
            alternative_cell: tuple[str, str, str],
        ) -> None:
            delta = scores[alternative_cell] - scores[reference_cell]
            name = (
                f"{split_id}__{factor}__"
                f"{alternative_cell[0]}__{alternative_cell[1]}__{alternative_cell[2]}"
                f"__vs__{reference_cell[0]}__{reference_cell[1]}__{reference_cell[2]}"
            )
            distribution_names.append(name)
            distribution_values.append(delta.astype(np.float32))
            comparison_rows.append(
                {
                    "comparison_id": name,
                    "split_regime": split_id,
                    "bootstrap_unit": unit_columns[split_id],
                    "factor": factor,
                    "reference_grid": reference_cell[0],
                    "reference_view": reference_cell[1],
                    "reference_geometry": reference_cell[2],
                    "alternative_grid": alternative_cell[0],
                    "alternative_view": alternative_cell[1],
                    "alternative_geometry": alternative_cell[2],
                    **comparison_summary(
                        delta, points[alternative_cell] - points[reference_cell]
                    ),
                }
            )

        for grid in grids:
            for view in views:
                for geometry in geometries[1:]:
                    add_comparison("geometry", (grid, view, geometries[0]), (grid, view, geometry))
        for view in views:
            for geometry in geometries:
                for grid in grids[1:]:
                    add_comparison("grid", (grids[0], view, geometry), (grid, view, geometry))
        for grid in grids:
            for geometry in geometries:
                for view in views[1:]:
                    add_comparison("view", (grid, views[0], geometry), (grid, view, geometry))
        for grid in grids:
            for geometry in geometries:
                add_comparison(
                    "fusion_strategy",
                    (grid, "s1_s2_input_fusion", geometry),
                    (grid, "s1_s2_feature_fusion", geometry),
                )

    comparisons = pd.DataFrame.from_records(comparison_rows)
    expected_rows = int(config["expected_comparison_rows"])
    if len(comparisons) != expected_rows:
        raise RuntimeError(f"Bootstrap comparisons {len(comparisons)} != {expected_rows}")
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons_path = args.output / "TEMPCNN_PAIRED_BOOTSTRAP_COMPARISONS.csv"
    distributions_path = args.output / "TEMPCNN_PAIRED_BOOTSTRAP_DISTRIBUTIONS.npz"
    output_audit_path = args.output / "TEMPCNN_PAIRED_BOOTSTRAP_AUDIT.json"
    comparisons.to_csv(comparisons_path, index=False)
    np.savez_compressed(
        distributions_path,
        comparison_id=np.asarray(distribution_names, dtype=str),
        delta=np.stack(distribution_values),
    )
    output_audit = {
        "audit_version": 1,
        "status": "verified",
        "bootstrap_id": config["bootstrap_id"],
        "method": "ordinary paired cluster bootstrap with replacement",
        "repetitions": repetitions,
        "metric": "pooled multiclass macro_f1 reconstructed from bootstrapped cluster counts",
        "comparison_rows": len(comparisons),
        "expected_comparison_rows": expected_rows,
        "factors": {
            str(key): int(value)
            for key, value in comparisons["factor"].value_counts().sort_index().items()
        },
        "comparisons_with_ci_excluding_zero": {
            str(key): int(value)
            for key, value in comparisons.loc[comparisons["ci_excludes_zero"]]
            ["factor"].value_counts().sort_index().items()
        },
        "split_audits": split_audits,
        "pairing": config["pairing"],
        "interpretation": "Intervals describe the frozen fixed-oracle TempCNN primary experiment.",
        "errors": [],
    }
    write_json(output_audit_path, output_audit)
    inputs = [
        args.config,
        primary_config_path,
        manifest_path,
        decision_path,
        audit_path,
        predictions_path,
        support_path,
        PROJECT_ROOT / "src" / "direction1_paired_bootstrap.py",
        Path(__file__),
    ]
    outputs = [comparisons_path, distributions_path, output_audit_path]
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
    print(json.dumps(output_audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
