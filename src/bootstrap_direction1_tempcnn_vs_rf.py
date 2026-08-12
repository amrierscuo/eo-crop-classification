"""Paired cluster bootstrap comparing TempCNN against the RF baseline."""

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
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_tempcnn_vs_rf_bootstrap_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_vs_rf_bootstrap"
GEOMETRIES = [
    "oracle_reference_instances",
    "empirical_rwanda_teacher",
    "empirical_rwanda_single_date",
    "empirical_rwanda_two_date",
]
GRIDS = [
    "native_reference",
    "lambert93_roundtrip_nearest",
    "lambert93_roundtrip_bilinear",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"TempCNN-vs-RF input contract failed: {path}")


def predictions_from_manifest(
    root: Path,
    manifest_sha256: str,
    decision_sha256: str,
    decision_name: str,
    predictions_name: str,
) -> tuple[pd.DataFrame, list[Path]]:
    manifest_path = root / "RUN_MANIFEST.json"
    decision_path = root / decision_name
    predictions_path = root / predictions_name
    verify(manifest_path, manifest_sha256)
    verify(decision_path, decision_sha256)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    if artifacts.get(portable(predictions_path)) != sha256_file(predictions_path):
        raise RuntimeError(f"Predictions differ from manifest: {predictions_path}")
    frame = pd.read_csv(predictions_path)
    frame["sample_id"] = frame["sample_id"].astype(str)
    return frame, [manifest_path, decision_path, predictions_path]


def score_estimators(
    rf: pd.DataFrame,
    tempcnn: pd.DataFrame,
    support: pd.DataFrame,
    split_id: str,
    unit_column: str,
    views: list[str],
    repetitions: int,
    seed: int,
) -> tuple[
    dict[tuple[str, str, str, str], np.ndarray],
    dict[tuple[str, str, str, str], float],
    dict[str, Any],
]:
    frames = []
    for estimator, source in (("random_forest", rf), ("tempcnn", tempcnn)):
        frame = source.loc[
            source["split_regime"].eq(split_id) & source["view"].isin(views)
        ].copy()
        frame["estimator"] = estimator
        frames.append(frame)
    selected = pd.concat(frames, ignore_index=True)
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
        (estimator, grid, view, geometry)
        for estimator in ("random_forest", "tempcnn")
        for grid in GRIDS
        for view in views
        for geometry in GEOMETRIES
    ]
    expected_index = sample_truth["sample_index"].to_numpy()
    packed = [true_counts]
    points: dict[tuple[str, str, str, str], float] = {}
    for cell in cells:
        frame = selected.loc[
            selected["estimator"].eq(cell[0])
            & selected["grid_condition"].eq(cell[1])
            & selected["view"].eq(cell[2])
            & selected["geometry_condition"].eq(cell[3]),
            ["sample_index", "prediction"],
        ].sort_values("sample_index")
        if not np.array_equal(frame["sample_index"].to_numpy(), expected_index):
            raise RuntimeError(f"Estimator prediction/sample pairing differs: {split_id}/{cell}")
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
        "split_regime": split_id,
        "unit_column": unit_column,
        "units": unit_count,
        "samples": len(sample_truth),
        "repetitions": repetitions,
        "seed": seed,
        "common_factor_cells_per_estimator": len(GRIDS) * len(views) * len(GEOMETRIES),
        "shared_resampling_across_estimators_and_cells": True,
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    repetitions = int(config["repetitions"])
    tempcnn_root = PROJECT_ROOT / config["tempcnn_run"]["root"]
    tempcnn, tempcnn_paths = predictions_from_manifest(
        tempcnn_root,
        config["tempcnn_run"]["manifest_sha256"],
        config["tempcnn_run"]["decision_sha256"],
        "TEMPCNN_PRIMARY_DECISION.json",
        "TEMPCNN_OOF_PREDICTIONS.csv.gz",
    )
    rf_root = PROJECT_ROOT / config["rf_run"]["root"]
    rf, rf_paths = predictions_from_manifest(
        rf_root,
        config["rf_run"]["manifest_sha256"],
        config["rf_run"]["decision_sha256"],
        "RF_SCREEN_DECISION.json",
        "RF_OOF_PREDICTIONS.csv.gz",
    )
    support_path = PROJECT_ROOT / config["classification_support"]["path"]
    verify(support_path, config["classification_support"]["sha256"])
    support = pd.read_csv(support_path)
    support["sample_id"] = support["sample_id"].astype(str)
    views = list(config["common_views"])
    rows: list[dict[str, Any]] = []
    names: list[str] = []
    distributions: list[np.ndarray] = []
    split_audits: dict[str, Any] = {}
    for split_index, (split_id, unit_column) in enumerate(config["bootstrap_units"].items()):
        scores, points, split_audit = score_estimators(
            rf,
            tempcnn,
            support,
            split_id,
            unit_column,
            views,
            repetitions,
            int(config["seed"]) + 10000 * (split_index + 1),
        )
        split_audits[split_id] = split_audit
        for grid in GRIDS:
            for view in views:
                for geometry in GEOMETRIES:
                    reference = (config["reference_estimator"], grid, view, geometry)
                    alternative = (config["alternative_estimator"], grid, view, geometry)
                    delta = scores[alternative] - scores[reference]
                    name = f"{split_id}__tempcnn_vs_rf__{grid}__{view}__{geometry}"
                    names.append(name)
                    distributions.append(delta.astype(np.float32))
                    rows.append(
                        {
                            "comparison_id": name,
                            "split_regime": split_id,
                            "bootstrap_unit": unit_column,
                            "reference_estimator": config["reference_estimator"],
                            "alternative_estimator": config["alternative_estimator"],
                            "grid_condition": grid,
                            "view": view,
                            "geometry_condition": geometry,
                            **comparison_summary(
                                delta, points[alternative] - points[reference]
                            ),
                        }
                    )
    comparisons = pd.DataFrame.from_records(rows)
    expected_rows = int(config["expected_comparison_rows"])
    if len(comparisons) != expected_rows:
        raise RuntimeError(f"Estimator comparisons {len(comparisons)} != {expected_rows}")
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons_path = args.output / "TEMPCNN_VS_RF_BOOTSTRAP_COMPARISONS.csv"
    distributions_path = args.output / "TEMPCNN_VS_RF_BOOTSTRAP_DISTRIBUTIONS.npz"
    audit_path = args.output / "TEMPCNN_VS_RF_BOOTSTRAP_AUDIT.json"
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
        "metric": "pooled multiclass macro_f1 reconstructed from bootstrapped cluster counts",
        "repetitions": repetitions,
        "comparison_rows": len(comparisons),
        "expected_comparison_rows": expected_rows,
        "positive_point_deltas": int((comparisons["point_delta"] > 0).sum()),
        "negative_point_deltas": int((comparisons["point_delta"] < 0).sum()),
        "ci_excludes_zero_positive": int(
            ((comparisons["ci95_low"] > 0) & comparisons["ci_excludes_zero"]).sum()
        ),
        "ci_excludes_zero_negative": int(
            ((comparisons["ci95_high"] < 0) & comparisons["ci_excludes_zero"]).sum()
        ),
        "split_audits": split_audits,
        "pairing": config["pairing"],
        "interpretation": config["interpretation"],
        "errors": [],
    }
    write_json(audit_path, audit)
    inputs = [
        args.config,
        *tempcnn_paths,
        *rf_paths,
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
