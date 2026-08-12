"""Run the frozen fixed-oracle Random Forest factorial screen for Direction 1."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from direction1_rf_screen import (
    classification_metrics,
    validate_oof_coverage,
    view_matrix,
)
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_rf_screen_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "rf_screen"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify_input(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"RF screen input contract failed: {path}")


def safe_key(*values: Any) -> str:
    return "__".join(str(value).replace("/", "_") for value in values)


def forest_parameters(config: dict[str, Any], random_state: int) -> dict[str, Any]:
    values = dict(config["random_forest"])
    values["random_state"] = int(random_state)
    return values


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    stage = PROJECT_ROOT / config["classification_stage"]["path"]
    verify_input(stage, config["classification_stage"]["sha256"])
    matrix_root = PROJECT_ROOT / config["model_matrix"]["root"]
    verify_input(matrix_root / "RUN_MANIFEST.json", config["model_matrix"]["manifest_sha256"])
    verify_input(matrix_root / "MODEL_MATRIX_AUDIT.json", config["model_matrix"]["audit_sha256"])
    verify_input(matrix_root / "SAMPLE_INDEX.csv", config["model_matrix"]["sample_index_sha256"])
    matrix_audit = json.loads((matrix_root / "MODEL_MATRIX_AUDIT.json").read_text(encoding="utf-8"))
    if matrix_audit.get("status") != "verified":
        raise RuntimeError("Verified model matrix audit is required")
    features = np.load(matrix_root / "FEATURES.npy", mmap_mode="r")
    presence = np.load(matrix_root / "PRESENCE.npy", mmap_mode="r")
    samples = pd.read_csv(matrix_root / "SAMPLE_INDEX.csv")
    y = samples["crop_class"].to_numpy(dtype=np.int16)
    geometries = list(config["geometry_conditions"])
    grids = list(config["grid_conditions"])
    views = dict(config["views"])
    splits = list(config["split_regimes"])
    if list(matrix_audit["geometry_conditions"]) != geometries:
        raise RuntimeError("Geometry order differs from the dense matrix")
    if list(matrix_audit["grid_conditions"]) != grids:
        raise RuntimeError("Grid order differs from the dense matrix")
    if len(samples) != features.shape[0] or len(samples) != presence.shape[0]:
        raise RuntimeError("Dense matrices and sample index differ in length")
    expected_tasks = int(config["expected_fit_tasks"])
    task_count = len(splits) * len(grids) * len(views) * 5
    if task_count != expected_tasks:
        raise RuntimeError(f"Configured task count {task_count} != {expected_tasks}")

    input_fingerprints = {
        "config_sha256": sha256_file(args.config),
        "model_matrix_manifest_sha256": config["model_matrix"]["manifest_sha256"],
        "features_sha256": sha256_file(matrix_root / "FEATURES.npy"),
        "presence_sha256": sha256_file(matrix_root / "PRESENCE.npy"),
        "sample_index_sha256": config["model_matrix"]["sample_index_sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output / "predictions"
    checkpoint_dir = args.output / "_checkpoints"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (split, grid, view_name, fold)
        for split in splits
        for grid in grids
        for view_name in views
        for fold in range(1, 6)
    ]
    resumed = 0
    computed = 0
    base_seed = int(config["seed"])
    for task_position, (split, grid, view_name, fold) in enumerate(tasks, start=1):
        split_id = str(split["id"])
        fold_column = str(split["fold_column"])
        grid_index = grids.index(grid)
        task_key = safe_key(split_id, grid, view_name, f"fold{fold}")
        prediction_path = prediction_dir / f"{task_key}.npz"
        checkpoint_path = checkpoint_dir / f"{task_position:03d}_{task_key}.json"
        valid_checkpoint = False
        if checkpoint_path.is_file() and prediction_path.is_file():
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            valid_checkpoint = bool(
                payload.get("checkpoint_version") == 1
                and payload.get("input_fingerprints") == input_fingerprints
                and payload.get("task_key") == task_key
                and int(payload.get("prediction_bytes", -1)) == prediction_path.stat().st_size
                and payload.get("prediction_sha256") == sha256_file(prediction_path)
            )
        if valid_checkpoint:
            resumed += 1
        else:
            test_indices = np.flatnonzero(samples[fold_column].to_numpy(dtype=int) == fold)
            train_indices = np.flatnonzero(samples[fold_column].to_numpy(dtype=int) != fold)
            if set(y[test_indices]) != set(range(1, 19)) or set(y[train_indices]) != set(range(1, 19)):
                raise RuntimeError(f"Fold lacks crop classes: {task_key}")
            x_train = view_matrix(
                features,
                presence,
                train_indices,
                geometry_index=0,
                grid_index=grid_index,
                view=views[view_name],
            )
            random_state = base_seed + task_position * 7919
            model = RandomForestClassifier(**forest_parameters(config, random_state))
            model.fit(x_train, y[train_indices])
            predictions = np.empty((len(geometries), len(test_indices)), dtype=np.int16)
            for geometry_index, _ in enumerate(geometries):
                x_test = view_matrix(
                    features,
                    presence,
                    test_indices,
                    geometry_index=geometry_index,
                    grid_index=grid_index,
                    view=views[view_name],
                )
                predictions[geometry_index] = model.predict(x_test).astype(np.int16)
            temporary = prediction_path.with_suffix(".part.npz")
            np.savez_compressed(
                temporary,
                sample_index=test_indices.astype(np.int32),
                y_true=y[test_indices].astype(np.int16),
                y_pred=predictions,
            )
            os.replace(temporary, prediction_path)
            payload = {
                "checkpoint_version": 1,
                "task_key": task_key,
                "split_regime": split_id,
                "fold_column": fold_column,
                "fold": fold,
                "grid_condition": grid,
                "view": view_name,
                "train_samples": len(train_indices),
                "test_samples": len(test_indices),
                "feature_count": int(x_train.shape[1]),
                "random_state": random_state,
                "model_parameters": forest_parameters(config, random_state),
                "prediction_path": portable(prediction_path),
                "prediction_bytes": prediction_path.stat().st_size,
                "prediction_sha256": sha256_file(prediction_path),
                "input_fingerprints": input_fingerprints,
            }
            temporary_checkpoint = checkpoint_path.with_suffix(".json.part")
            write_json(temporary_checkpoint, payload)
            os.replace(temporary_checkpoint, checkpoint_path)
            computed += 1
        write_json(
            args.output / "RUN_PROGRESS.json",
            {
                "status": "in_progress" if task_position < len(tasks) else "fits_complete",
                "fit_tasks_complete": task_position,
                "fit_tasks_total": len(tasks),
                "resumed_tasks": resumed,
                "computed_tasks": computed,
                "input_fingerprints": input_fingerprints,
            },
        )
        print(
            f"RF {task_position:03d}/{len(tasks):03d} {task_key} "
            f"resumed={resumed} computed={computed}",
            flush=True,
        )

    fold_metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    oof_audits: dict[str, Any] = {}
    for split in splits:
        split_id = str(split["id"])
        for grid in grids:
            for view_name in views:
                test_sets: list[np.ndarray] = []
                for fold in range(1, 6):
                    task_key = safe_key(split_id, grid, view_name, f"fold{fold}")
                    with np.load(prediction_dir / f"{task_key}.npz", allow_pickle=False) as bundle:
                        test_indices = np.asarray(bundle["sample_index"], dtype=np.int64)
                        true = np.asarray(bundle["y_true"], dtype=np.int16)
                        predicted = np.asarray(bundle["y_pred"], dtype=np.int16)
                    test_sets.append(test_indices)
                    oracle_prediction = predicted[0]
                    for geometry_index, geometry in enumerate(geometries):
                        metric = classification_metrics(true, predicted[geometry_index])
                        fold_metric_rows.append(
                            {
                                "split_regime": split_id,
                                "fold": fold,
                                "grid_condition": grid,
                                "view": view_name,
                                "geometry_condition": geometry,
                                "samples": len(test_indices),
                                "macro_f1": metric["macro_f1"],
                                "balanced_accuracy": metric["balanced_accuracy"],
                                "prediction_disagreement_vs_oracle": float(
                                    np.mean(predicted[geometry_index] != oracle_prediction)
                                ),
                                **{
                                    f"f1_class_{label}": value
                                    for label, value in metric["per_class_f1"].items()
                                },
                            }
                        )
                        for position, sample_index in enumerate(test_indices):
                            prediction_rows.append(
                                {
                                    "sample_index": int(sample_index),
                                    "sample_id": str(samples.iloc[sample_index]["sample_id"]),
                                    "crop_class": int(true[position]),
                                    "split_regime": split_id,
                                    "fold": fold,
                                    "grid_condition": grid,
                                    "view": view_name,
                                    "geometry_condition": geometry,
                                    "prediction": int(predicted[geometry_index, position]),
                                }
                            )
                audit_key = safe_key(split_id, grid, view_name)
                coverage = validate_oof_coverage(test_sets, len(samples))
                if not coverage["passed"]:
                    raise RuntimeError(f"OOF coverage failed: {audit_key}")
                oof_audits[audit_key] = coverage

    fold_metrics = pd.DataFrame.from_records(fold_metric_rows)
    oof_predictions = pd.DataFrame.from_records(prediction_rows)
    expected_prediction_rows = int(config["expected_oof_prediction_rows"])
    if len(oof_predictions) != expected_prediction_rows:
        raise RuntimeError(
            f"OOF predictions {len(oof_predictions)} != {expected_prediction_rows}"
        )
    summary_rows: list[dict[str, Any]] = []
    for keys, subset in oof_predictions.groupby(
        ["split_regime", "grid_condition", "view", "geometry_condition"], sort=True
    ):
        metric = classification_metrics(
            subset["crop_class"].to_numpy(), subset["prediction"].to_numpy()
        )
        oracle = oof_predictions.loc[
            oof_predictions["split_regime"].eq(keys[0])
            & oof_predictions["grid_condition"].eq(keys[1])
            & oof_predictions["view"].eq(keys[2])
            & oof_predictions["geometry_condition"].eq(geometries[0]),
            ["sample_index", "prediction"],
        ].set_index("sample_index")["prediction"]
        aligned_oracle = subset["sample_index"].map(oracle).to_numpy()
        summary_rows.append(
            {
                "split_regime": keys[0],
                "grid_condition": keys[1],
                "view": keys[2],
                "geometry_condition": keys[3],
                "samples": len(subset),
                "macro_f1": metric["macro_f1"],
                "balanced_accuracy": metric["balanced_accuracy"],
                "prediction_disagreement_vs_oracle": float(
                    np.mean(subset["prediction"].to_numpy() != aligned_oracle)
                ),
                **{
                    f"f1_class_{label}": value
                    for label, value in metric["per_class_f1"].items()
                },
            }
        )
    summary = pd.DataFrame.from_records(summary_rows)
    oracle_scores = summary.loc[
        summary["geometry_condition"].eq(geometries[0]),
        ["split_regime", "grid_condition", "view", "macro_f1", "balanced_accuracy"],
    ].rename(
        columns={
            "macro_f1": "oracle_macro_f1",
            "balanced_accuracy": "oracle_balanced_accuracy",
        }
    )
    effects = summary.merge(
        oracle_scores,
        on=["split_regime", "grid_condition", "view"],
        how="left",
        validate="many_to_one",
    )
    effects["macro_f1_delta_vs_oracle"] = effects["macro_f1"] - effects["oracle_macro_f1"]
    effects["balanced_accuracy_delta_vs_oracle"] = (
        effects["balanced_accuracy"] - effects["oracle_balanced_accuracy"]
    )
    effects = effects.loc[~effects["geometry_condition"].eq(geometries[0])].copy()

    fold_path = args.output / "RF_FOLD_METRICS.csv"
    summary_path = args.output / "RF_OOF_SUMMARY.csv"
    effects_path = args.output / "RF_GEOMETRY_EFFECTS.csv"
    predictions_path = args.output / "RF_OOF_PREDICTIONS.csv.gz"
    decision_path = args.output / "RF_SCREEN_DECISION.json"
    fold_metrics.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)
    effects.to_csv(effects_path, index=False)
    oof_predictions.to_csv(predictions_path, index=False, compression="gzip")
    decision = {
        "decision_version": 1,
        "status": "rf_screen_complete",
        "screen_id": config["screen_id"],
        "model_role": "fixed-oracle sanity baseline, not the primary temporal model",
        "samples": len(samples),
        "fit_tasks": len(tasks),
        "oof_prediction_rows": len(oof_predictions),
        "split_regimes": [value["id"] for value in splits],
        "grid_conditions": grids,
        "views": list(views),
        "geometry_conditions": geometries,
        "excluded_view": config["excluded_view"],
        "oof_coverage_all_passed": all(value["passed"] for value in oof_audits.values()),
        "effect_rows": len(effects),
        "best_oracle_screen_cell": summary.loc[
            summary["geometry_condition"].eq(geometries[0])
        ].sort_values("macro_f1", ascending=False).iloc[0].to_dict(),
        "next_path": "paired_bootstrap_rf_screen_and_prepare_tempcnn",
    }
    write_json(decision_path, decision)
    progress = json.loads((args.output / "RUN_PROGRESS.json").read_text(encoding="utf-8"))
    progress.update(status="completed", oof_prediction_rows=len(oof_predictions))
    write_json(args.output / "RUN_PROGRESS.json", progress)
    compact_outputs = [fold_path, summary_path, effects_path, predictions_path, decision_path]
    prediction_outputs = sorted(prediction_dir.glob("*.npz"))
    inputs = [
        args.config,
        stage,
        matrix_root / "RUN_MANIFEST.json",
        matrix_root / "MODEL_MATRIX_AUDIT.json",
        matrix_root / "FEATURES.npy",
        matrix_root / "PRESENCE.npy",
        matrix_root / "SAMPLE_INDEX.csv",
        Path(__file__),
    ]
    write_json(
        args.output / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed",
            "python": sys.version,
            "platform": platform.platform(),
            "sklearn": __import__("sklearn").__version__,
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in inputs
            ],
            "artifacts": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in compact_outputs + prediction_outputs
            ],
        },
    )
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
