"""Paired cluster bootstrap for spatial versus official TempCNN split regimes."""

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
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_tempcnn_split_bootstrap_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_split_bootstrap"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"TempCNN split-bootstrap input contract failed: {path}")


def split_scores(
    predictions: pd.DataFrame,
    support: pd.DataFrame,
    reference_split: str,
    alternative_split: str,
    unit_column: str,
    geometries: list[str],
    grids: list[str],
    views: list[str],
    repetitions: int,
    seed: int,
) -> tuple[
    dict[tuple[str, str, str, str], np.ndarray],
    dict[tuple[str, str, str, str], float],
    dict[str, Any],
]:
    selected = predictions.loc[
        predictions["split_regime"].isin([reference_split, alternative_split])
    ].copy()
    sample_truth = (
        selected[["sample_index", "sample_id", "crop_class"]]
        .drop_duplicates("sample_index")
        .sort_values("sample_index")
    )
    units = support[["sample_id", unit_column]].copy()
    units["sample_id"] = units["sample_id"].astype(str)
    sample_truth["sample_id"] = sample_truth["sample_id"].astype(str)
    sample_truth = sample_truth.merge(units, on="sample_id", how="left", validate="one_to_one")
    if sample_truth[unit_column].isna().any():
        raise RuntimeError(f"Missing bootstrap unit: {unit_column}")
    unit_codes, unit_names = factorize_units(sample_truth[unit_column])
    unit_count = len(unit_names)
    y_true = sample_truth["crop_class"].to_numpy(dtype=np.int16)
    true_counts, _, _ = unit_class_counts(unit_codes, y_true, y_true, unit_count)
    cells = [
        (split, grid, view, geometry)
        for split in (reference_split, alternative_split)
        for grid in grids
        for view in views
        for geometry in geometries
    ]
    expected_index = sample_truth["sample_index"].to_numpy()
    packed = [true_counts]
    points: dict[tuple[str, str, str, str], float] = {}
    for cell in cells:
        frame = selected.loc[
            selected["split_regime"].eq(cell[0])
            & selected["grid_condition"].eq(cell[1])
            & selected["view"].eq(cell[2])
            & selected["geometry_condition"].eq(cell[3]),
            ["sample_index", "prediction"],
        ].sort_values("sample_index")
        if not np.array_equal(frame["sample_index"].to_numpy(), expected_index):
            raise RuntimeError(f"Prediction/sample pairing differs: {cell}")
        _, predicted_counts, true_positive_counts = unit_class_counts(
            unit_codes,
            y_true,
            frame["prediction"].to_numpy(dtype=np.int16),
            unit_count,
        )
        packed.extend([predicted_counts, true_positive_counts])
        points[cell] = float(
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
    scores: dict[tuple[str, str, str, str], np.ndarray] = {}
    offset = 18
    for cell in cells:
        scores[cell] = macro_f1_from_counts(
            true_bootstrap,
            bootstrapped[:, offset : offset + 18],
            bootstrapped[:, offset + 18 : offset + 36],
        )
        offset += 36
    return scores, points, {
        "reference_split": reference_split,
        "alternative_split": alternative_split,
        "unit_column": unit_column,
        "units": unit_count,
        "samples": len(sample_truth),
        "cell_count_including_both_splits": len(cells),
        "repetitions": repetitions,
        "seed": seed,
        "shared_resampling_across_both_splits_and_all_factor_cells": True,
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    repetitions = int(config["repetitions"])
    primary_config_path = PROJECT_ROOT / config["primary_config"]["path"]
    verify(primary_config_path, config["primary_config"]["sha256"])
    primary_config = json.loads(primary_config_path.read_text(encoding="utf-8"))
    primary_root = PROJECT_ROOT / config["primary_run"]["root"]
    manifest_path = primary_root / "RUN_MANIFEST.json"
    decision_path = primary_root / "TEMPCNN_PRIMARY_DECISION.json"
    primary_audit_path = primary_root / "TEMPCNN_PRIMARY_AUDIT.json"
    verify(manifest_path, config["primary_run"]["manifest_sha256"])
    verify(decision_path, config["primary_run"]["decision_sha256"])
    verify(primary_audit_path, config["primary_run"]["audit_sha256"])
    predictions_path = primary_root / "TEMPCNN_OOF_PREDICTIONS.csv.gz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_hashes = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    if artifact_hashes.get(portable(predictions_path)) != sha256_file(predictions_path):
        raise RuntimeError("TempCNN predictions differ from the primary manifest")
    support_path = PROJECT_ROOT / config["classification_support"]["path"]
    verify(support_path, config["classification_support"]["sha256"])
    predictions = pd.read_csv(predictions_path)
    predictions["sample_id"] = predictions["sample_id"].astype(str)
    support = pd.read_csv(support_path)
    support["sample_id"] = support["sample_id"].astype(str)
    reference_split = str(config["reference_split"])
    geometries = list(primary_config["evaluation_geometries"])
    grids = list(primary_config["grid_conditions"])
    views = list(primary_config["views"])
    rows: list[dict[str, Any]] = []
    names: list[str] = []
    distributions: list[np.ndarray] = []
    split_audits: dict[str, Any] = {}
    for split_index, (alternative_split, unit_column) in enumerate(
        config["alternative_splits"].items()
    ):
        scores, points, split_audit = split_scores(
            predictions,
            support,
            reference_split,
            alternative_split,
            unit_column,
            geometries,
            grids,
            views,
            repetitions,
            int(config["seed"]) + 10000 * (split_index + 1),
        )
        split_audits[alternative_split] = split_audit
        for grid in grids:
            for view in views:
                for geometry in geometries:
                    reference = (reference_split, grid, view, geometry)
                    alternative = (alternative_split, grid, view, geometry)
                    delta = scores[alternative] - scores[reference]
                    name = (
                        f"{alternative_split}__vs__{reference_split}__"
                        f"{grid}__{view}__{geometry}"
                    )
                    names.append(name)
                    distributions.append(delta.astype(np.float32))
                    rows.append(
                        {
                            "comparison_id": name,
                            "reference_split": reference_split,
                            "alternative_split": alternative_split,
                            "bootstrap_unit": unit_column,
                            "grid_condition": grid,
                            "view": view,
                            "geometry_condition": geometry,
                            "interpretation": config["interpretation"][alternative_split],
                            **comparison_summary(
                                delta, points[alternative] - points[reference]
                            ),
                        }
                    )
    comparisons = pd.DataFrame.from_records(rows)
    expected_rows = int(config["expected_comparison_rows"])
    if len(comparisons) != expected_rows:
        raise RuntimeError(f"Split comparisons {len(comparisons)} != {expected_rows}")
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons_path = args.output / "TEMPCNN_SPLIT_BOOTSTRAP_COMPARISONS.csv"
    distributions_path = args.output / "TEMPCNN_SPLIT_BOOTSTRAP_DISTRIBUTIONS.npz"
    audit_path = args.output / "TEMPCNN_SPLIT_BOOTSTRAP_AUDIT.json"
    comparisons.to_csv(comparisons_path, index=False)
    np.savez_compressed(
        distributions_path,
        comparison_id=np.asarray(names, dtype=str),
        delta=np.stack(distributions),
    )
    audit = {
        "audit_version": 1,
        "status": "verified",
        "bootstrap_id": config["bootstrap_id"],
        "method": "ordinary paired cluster bootstrap with replacement",
        "repetitions": repetitions,
        "metric": "pooled multiclass macro_f1 reconstructed from bootstrapped cluster counts",
        "comparison_rows": len(comparisons),
        "expected_comparison_rows": expected_rows,
        "comparisons_with_ci_excluding_zero": {
            str(key): int(value)
            for key, value in comparisons.loc[comparisons["ci_excludes_zero"]]
            ["alternative_split"].value_counts().sort_index().items()
        },
        "split_audits": split_audits,
        "pairing": config["pairing"],
        "interpretation": config["interpretation"],
        "errors": [],
    }
    write_json(audit_path, audit)
    inputs = [
        args.config,
        primary_config_path,
        manifest_path,
        decision_path,
        primary_audit_path,
        predictions_path,
        support_path,
        PROJECT_ROOT / "src" / "direction1_paired_bootstrap.py",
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
