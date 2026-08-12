"""Run the frozen 2,000-repetition paired cluster bootstrap for the RF screen."""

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
DEFAULT_RF_CONFIG = PROJECT_ROOT / "configs" / "direction1_rf_screen_v1.json"
DEFAULT_RF_ROOT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "rf_screen"
DEFAULT_SUPPORT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "classification_support"
    / "COMMON_CLASSIFICATION_SUPPORT.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "rf_bootstrap"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rf-config", type=Path, default=DEFAULT_RF_CONFIG)
    parser.add_argument("--rf-root", type=Path, default=DEFAULT_RF_ROOT)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repetitions", type=int, default=2000)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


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
) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str, str], float], dict[str, Any]]:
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
    unit_codes, unit_names = factorize_units(sample_truth[unit_column])
    unit_count = len(unit_names)
    y_true = sample_truth["crop_class"].to_numpy(dtype=np.int16)
    true_counts, _, _ = unit_class_counts(
        unit_codes, y_true, y_true, unit_count=unit_count
    )
    cells = [
        (grid, view, geometry)
        for grid in grids
        for view in views
        for geometry in geometries
    ]
    packed = [true_counts]
    point_scores: dict[tuple[str, str, str], float] = {}
    for cell in cells:
        cell_frame = subset.loc[
            subset["grid_condition"].eq(cell[0])
            & subset["view"].eq(cell[1])
            & subset["geometry_condition"].eq(cell[2]),
            ["sample_index", "prediction"],
        ].sort_values("sample_index")
        if not np.array_equal(
            cell_frame["sample_index"].to_numpy(), sample_truth["sample_index"].to_numpy()
        ):
            raise RuntimeError(f"Prediction/sample pairing differs: {split_id}/{cell}")
        _, predicted_counts, true_positive_counts = unit_class_counts(
            unit_codes,
            y_true,
            cell_frame["prediction"].to_numpy(dtype=np.int16),
            unit_count=unit_count,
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
        predicted_bootstrap = bootstrapped[:, offset : offset + 18]
        true_positive_bootstrap = bootstrapped[:, offset + 18 : offset + 36]
        scores[cell] = macro_f1_from_counts(
            true_bootstrap, predicted_bootstrap, true_positive_bootstrap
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
    }


def main() -> int:
    args = parse_args()
    if args.repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive")
    config = json.loads(args.rf_config.read_text(encoding="utf-8"))
    decision_path = args.rf_root / "RF_SCREEN_DECISION.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision.get("status") != "rf_screen_complete":
        raise RuntimeError("Completed RF screen is required")
    predictions_path = args.rf_root / "RF_OOF_PREDICTIONS.csv.gz"
    predictions = pd.read_csv(predictions_path)
    predictions["sample_id"] = predictions["sample_id"].astype(str)
    support = pd.read_csv(args.support)
    support["sample_id"] = support["sample_id"].astype(str)
    geometries = list(config["geometry_conditions"])
    grids = list(config["grid_conditions"])
    views = list(config["views"])
    unit_columns = {
        "official": "patch_id",
        "spatial_1000m": "block_1000m_id",
        "spatial_5000m": "block_5000m_id",
    }
    comparison_rows: list[dict[str, Any]] = []
    distribution_names: list[str] = []
    distribution_values: list[np.ndarray] = []
    split_audits: dict[str, Any] = {}
    base_seed = int(config["seed"])
    for split_index, split in enumerate(config["split_regimes"]):
        split_id = str(split["id"])
        scores, points, audit = score_table_for_split(
            predictions,
            support,
            split_id,
            unit_columns[split_id],
            geometries,
            grids,
            views,
            args.repetitions,
            base_seed + 10000 * (split_index + 1),
        )
        split_audits[split_id] = audit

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
                    add_comparison(
                        "geometry",
                        (grid, view, geometries[0]),
                        (grid, view, geometry),
                    )
        for view in views:
            for geometry in geometries:
                for grid in grids[1:]:
                    add_comparison(
                        "grid",
                        (grids[0], view, geometry),
                        (grid, view, geometry),
                    )
        for grid in grids:
            for geometry in geometries:
                for view in views[1:]:
                    add_comparison(
                        "view",
                        (grid, views[0], geometry),
                        (grid, view, geometry),
                    )

    comparisons = pd.DataFrame.from_records(comparison_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons_path = args.output / "RF_PAIRED_BOOTSTRAP_COMPARISONS.csv"
    distributions_path = args.output / "RF_PAIRED_BOOTSTRAP_DISTRIBUTIONS.npz"
    audit_path = args.output / "RF_PAIRED_BOOTSTRAP_AUDIT.json"
    comparisons.to_csv(comparisons_path, index=False)
    np.savez_compressed(
        distributions_path,
        comparison_id=np.asarray(distribution_names, dtype=str),
        delta=np.stack(distribution_values),
    )
    audit = {
        "audit_version": 1,
        "status": "verified",
        "method": "ordinary paired cluster bootstrap with replacement",
        "repetitions": args.repetitions,
        "metric": "pooled multiclass macro_f1 reconstructed from bootstrapped cluster counts",
        "comparison_rows": len(comparisons),
        "expected_comparison_rows": 225,
        "factors": {
            str(key): int(value)
            for key, value in comparisons["factor"].value_counts().sort_index().items()
        },
        "split_audits": split_audits,
        "pairing": "One shared cluster-resampling matrix is reused across every factor cell within a split regime.",
        "interpretation": "Intervals describe the fixed-oracle RF screen only; they are not the primary TempCNN/GRU result.",
        "errors": [],
    }
    if len(comparisons) != 225:
        raise RuntimeError(f"Bootstrap comparisons {len(comparisons)} != 225")
    write_json(audit_path, audit)
    inputs = [
        args.rf_config,
        args.rf_root / "RUN_MANIFEST.json",
        decision_path,
        predictions_path,
        args.support,
        Path(__file__),
    ]
    outputs = [comparisons_path, distributions_path, audit_path]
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
