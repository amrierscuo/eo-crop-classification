"""Run the frozen fixed-oracle TempCNN primary experiment for Direction 1."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from direction1_rf_screen import classification_metrics, validate_oof_coverage
from direction1_tempcnn import predict_model, seed_everything, train_model
from direction2_core import sha256_file, write_json
from smoke_direction1_tempcnn import build_model, prepared_arrays


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_tempcnn_primary_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_primary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def safe_key(*values: Any) -> str:
    return "__".join(str(value).replace("/", "_") for value in values)


def verify_contracts(config: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for contract in config["input_contracts"]:
        path = PROJECT_ROOT / contract["path"]
        if not path.is_file() or sha256_file(path) != contract["sha256"]:
            raise RuntimeError(f"TempCNN input contract failed: {path}")
        paths.append(path)
    return paths


def task_definitions(config: dict[str, Any]) -> list[tuple[dict[str, Any], str, str, int]]:
    return [
        (split, grid, view_name, fold)
        for split in config["split_regimes"]
        for grid in config["grid_conditions"]
        for view_name in config["views"]
        for fold in range(1, 6)
    ]


def outer_split_indices(
    samples: pd.DataFrame, fold_column: str, test_fold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    validation_fold = test_fold % 5 + 1
    folds = samples[fold_column].to_numpy(dtype=np.int16)
    train_indices = np.flatnonzero(~np.isin(folds, [test_fold, validation_fold]))
    validation_indices = np.flatnonzero(folds == validation_fold)
    test_indices = np.flatnonzero(folds == test_fold)
    return train_indices, validation_indices, test_indices, validation_fold


def valid_checkpoint(
    checkpoint_path: Path,
    prediction_path: Path,
    model_path: Path,
    task_key: str,
    fingerprints: dict[str, str],
) -> bool:
    if not checkpoint_path.is_file() or not prediction_path.is_file() or not model_path.is_file():
        return False
    try:
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        return bool(
            payload.get("checkpoint_version") == 1
            and payload.get("task_key") == task_key
            and payload.get("input_fingerprints") == fingerprints
            and int(payload.get("prediction_bytes", -1)) == prediction_path.stat().st_size
            and payload.get("prediction_sha256") == sha256_file(prediction_path)
            and int(payload.get("model_bytes", -1)) == model_path.stat().st_size
            and payload.get("model_sha256") == sha256_file(model_path)
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".part.pt")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def normalizer_payload(
    normalizers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {
            "mean": torch.from_numpy(np.asarray(values[0], dtype=np.float32).copy()),
            "scale": torch.from_numpy(np.asarray(values[1], dtype=np.float32).copy()),
        }
        for name, values in normalizers.items()
    }


def ensure_all_classes(labels: np.ndarray, subsets: list[np.ndarray], task_key: str) -> None:
    required = set(range(1, 19))
    if any(set(labels[indices]) != required for indices in subsets):
        raise RuntimeError(f"Train/validation/test subset lacks crop classes: {task_key}")


def aggregate_results(
    output: Path,
    config: dict[str, Any],
    samples: pd.DataFrame,
    labels: np.ndarray,
    tasks: list[tuple[dict[str, Any], str, str, int]],
) -> tuple[list[Path], dict[str, Any]]:
    geometries = list(config["evaluation_geometries"])
    prediction_dir = output / "predictions"
    checkpoint_dir = output / "_checkpoints"
    fold_metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    model_index_rows: list[dict[str, Any]] = []
    coverage_sets: dict[str, list[np.ndarray]] = {}

    for task_position, (split, grid, view_name, fold) in enumerate(tasks, start=1):
        split_id = str(split["id"])
        task_key = safe_key(split_id, grid, view_name, f"fold{fold}")
        prediction_path = prediction_dir / f"{task_key}.npz"
        checkpoint_path = checkpoint_dir / f"{task_position:03d}_{task_key}.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        with np.load(prediction_path, allow_pickle=False) as bundle:
            test_indices = np.asarray(bundle["sample_index"], dtype=np.int64)
            true = np.asarray(bundle["y_true"], dtype=np.int16)
            predicted = np.asarray(bundle["y_pred"], dtype=np.int16)
        if predicted.shape != (len(geometries), len(test_indices)):
            raise RuntimeError(f"Prediction geometry shape failed: {task_key}")
        if not np.array_equal(true, labels[test_indices]):
            raise RuntimeError(f"Prediction labels differ from sample index: {task_key}")
        coverage_key = safe_key(split_id, grid, view_name)
        coverage_sets.setdefault(coverage_key, []).append(test_indices)
        oracle_prediction = predicted[0]
        for geometry_index, geometry in enumerate(geometries):
            metric = classification_metrics(true, predicted[geometry_index])
            fold_metric_rows.append(
                {
                    "split_regime": split_id,
                    "fold": fold,
                    "validation_fold": int(checkpoint["validation_fold"]),
                    "grid_condition": grid,
                    "view": view_name,
                    "geometry_condition": geometry,
                    "samples": len(test_indices),
                    "best_epoch": int(checkpoint["best_epoch"]),
                    "best_validation_macro_f1": float(
                        checkpoint["best_validation_macro_f1"]
                    ),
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
            prediction_rows.extend(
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
                for position, sample_index in enumerate(test_indices)
            )
        history_rows.extend(
            {
                "task_position": task_position,
                "task_key": task_key,
                "split_regime": split_id,
                "grid_condition": grid,
                "view": view_name,
                "fold": fold,
                **epoch,
            }
            for epoch in checkpoint["history"]
        )
        model_index_rows.append(
            {
                "task_position": task_position,
                "task_key": task_key,
                "split_regime": split_id,
                "grid_condition": grid,
                "view": view_name,
                "test_fold": fold,
                "validation_fold": int(checkpoint["validation_fold"]),
                "seed": int(checkpoint["seed"]),
                "train_samples": int(checkpoint["train_samples"]),
                "validation_samples": int(checkpoint["validation_samples"]),
                "test_samples": int(checkpoint["test_samples"]),
                "best_epoch": int(checkpoint["best_epoch"]),
                "epochs_ran": int(checkpoint["epochs_ran"]),
                "best_validation_macro_f1": float(
                    checkpoint["best_validation_macro_f1"]
                ),
                "training_seconds": float(checkpoint["training_seconds"]),
                "model_path": str(checkpoint["model_path"]),
                "model_sha256": str(checkpoint["model_sha256"]),
            }
        )

    oof_audits = {
        key: validate_oof_coverage(indices, len(samples))
        for key, indices in coverage_sets.items()
    }
    if not all(value["passed"] for value in oof_audits.values()):
        raise RuntimeError("At least one TempCNN OOF coverage audit failed")

    fold_metrics = pd.DataFrame.from_records(fold_metric_rows)
    oof_predictions = pd.DataFrame.from_records(prediction_rows)
    expected_rows = (
        len(samples)
        * len(config["split_regimes"])
        * len(config["grid_conditions"])
        * len(config["views"])
        * len(geometries)
    )
    if len(oof_predictions) != expected_rows:
        raise RuntimeError(f"OOF prediction rows {len(oof_predictions)} != {expected_rows}")

    summary_rows: list[dict[str, Any]] = []
    group_columns = ["split_regime", "grid_condition", "view", "geometry_condition"]
    for keys, subset in oof_predictions.groupby(group_columns, sort=True):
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
                **dict(zip(group_columns, keys)),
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

    fold_path = output / "TEMPCNN_FOLD_METRICS.csv"
    summary_path = output / "TEMPCNN_OOF_SUMMARY.csv"
    effects_path = output / "TEMPCNN_GEOMETRY_EFFECTS.csv"
    predictions_path = output / "TEMPCNN_OOF_PREDICTIONS.csv.gz"
    history_path = output / "TEMPCNN_TRAINING_HISTORY.csv"
    model_index_path = output / "TEMPCNN_MODEL_INDEX.csv"
    audit_path = output / "TEMPCNN_PRIMARY_AUDIT.json"
    fold_metrics.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)
    effects.to_csv(effects_path, index=False)
    oof_predictions.to_csv(predictions_path, index=False, compression="gzip")
    pd.DataFrame.from_records(history_rows).to_csv(history_path, index=False)
    model_index = pd.DataFrame.from_records(model_index_rows)
    model_index.to_csv(model_index_path, index=False)
    audit = {
        "audit_version": 1,
        "status": "verified",
        "fit_tasks": len(tasks),
        "model_files": len(list((output / "models").glob("*.pt"))),
        "prediction_files": len(list(prediction_dir.glob("*.npz"))),
        "oof_prediction_rows": len(oof_predictions),
        "expected_oof_prediction_rows": expected_rows,
        "oof_cells": len(oof_audits),
        "oof_coverage_all_passed": all(value["passed"] for value in oof_audits.values()),
        "minimum_test_appearances": min(
            value["minimum_test_appearances"] for value in oof_audits.values()
        ),
        "maximum_test_appearances": max(
            value["maximum_test_appearances"] for value in oof_audits.values()
        ),
        "all_classes_in_every_fold_metric": bool(
            fold_metrics[[f"f1_class_{label}" for label in range(1, 19)]].notna().all().all()
        ),
        "total_training_seconds": float(model_index["training_seconds"].sum()),
        "median_best_epoch": float(model_index["best_epoch"].median()),
        "median_epochs_ran": float(model_index["epochs_ran"].median()),
    }
    write_json(audit_path, audit)
    return [
        fold_path,
        summary_path,
        effects_path,
        predictions_path,
        history_path,
        model_index_path,
        audit_path,
    ], audit


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    contract_paths = verify_contracts(config)
    matrix_root = PROJECT_ROOT / config["model_matrix_root"]
    features_path = matrix_root / "FEATURES.npy"
    presence_path = matrix_root / "PRESENCE.npy"
    samples_path = matrix_root / "SAMPLE_INDEX.csv"
    features = np.load(features_path, mmap_mode="r")
    presence = np.load(presence_path, mmap_mode="r")
    samples = pd.read_csv(samples_path)
    labels = samples["crop_class"].to_numpy(dtype=np.int16)
    if len(samples) != len(features) or len(samples) != len(presence):
        raise RuntimeError("Dense matrices and sample index differ in length")
    tasks = task_definitions(config)
    if len(tasks) != int(config["expected_primary_fit_tasks"]):
        raise RuntimeError(
            f"Configured task count {len(tasks)} != {config['expected_primary_fit_tasks']}"
        )

    core_path = PROJECT_ROOT / "src" / "direction1_tempcnn.py"
    preparation_path = PROJECT_ROOT / "src" / "smoke_direction1_tempcnn.py"
    input_fingerprints = {
        "config_sha256": sha256_file(args.config),
        "model_matrix_manifest_sha256": sha256_file(matrix_root / "RUN_MANIFEST.json"),
        "features_sha256": sha256_file(features_path),
        "presence_sha256": sha256_file(presence_path),
        "sample_index_sha256": sha256_file(samples_path),
        "tempcnn_core_sha256": sha256_file(core_path),
        "preparation_sha256": sha256_file(preparation_path),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    geometries = list(config["evaluation_geometries"])
    grids = list(config["grid_conditions"])
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output / "predictions"
    model_dir = args.output / "models"
    checkpoint_dir = args.output / "_checkpoints"
    for directory in (prediction_dir, model_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Frozen TempCNN primary run requires CUDA")
    base_seed = int(config["seed"])
    resumed = 0
    computed = 0
    durations: list[float] = []
    started = time.perf_counter()

    for task_position, (split, grid, view_name, fold) in enumerate(tasks, start=1):
        split_id = str(split["id"])
        fold_column = str(split["fold_column"])
        grid_index = grids.index(grid)
        task_key = safe_key(split_id, grid, view_name, f"fold{fold}")
        prediction_path = prediction_dir / f"{task_key}.npz"
        model_path = model_dir / f"{task_key}.pt"
        checkpoint_path = checkpoint_dir / f"{task_position:03d}_{task_key}.json"

        if valid_checkpoint(
            checkpoint_path, prediction_path, model_path, task_key, input_fingerprints
        ):
            resumed += 1
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            durations.append(float(checkpoint["training_seconds"]))
            detail = (
                f"resumed epoch={checkpoint['best_epoch']} "
                f"seconds={float(checkpoint['training_seconds']):.1f}"
            )
        else:
            train_indices, validation_indices, test_indices, validation_fold = (
                outer_split_indices(samples, fold_column, fold)
            )
            ensure_all_classes(
                labels, [train_indices, validation_indices, test_indices], task_key
            )
            view = config["views"][view_name]
            train_arrays, normalizers = prepared_arrays(
                features, presence, train_indices, 0, grid_index, view, None
            )
            validation_arrays, _ = prepared_arrays(
                features,
                presence,
                validation_indices,
                0,
                grid_index,
                view,
                normalizers,
            )
            task_seed = base_seed + task_position * 7919
            seed_everything(task_seed)
            model = build_model(view, train_arrays, config["architecture"])
            torch.cuda.synchronize()
            task_started = time.perf_counter()
            result = train_model(
                model,
                train_arrays,
                labels[train_indices],
                validation_arrays,
                labels[validation_indices],
                config["optimization"],
                device,
                task_seed,
            )
            predictions = np.empty((len(geometries), len(test_indices)), dtype=np.int16)
            for geometry_index, _ in enumerate(geometries):
                test_arrays, _ = prepared_arrays(
                    features,
                    presence,
                    test_indices,
                    geometry_index,
                    grid_index,
                    view,
                    normalizers,
                )
                predictions[geometry_index] = predict_model(
                    result.model,
                    test_arrays,
                    int(config["optimization"]["batch_size"]),
                    device,
                )
            torch.cuda.synchronize()
            training_seconds = time.perf_counter() - task_started

            temporary_prediction = prediction_path.with_suffix(".part.npz")
            np.savez_compressed(
                temporary_prediction,
                sample_index=test_indices.astype(np.int32),
                y_true=labels[test_indices].astype(np.int16),
                y_pred=predictions,
            )
            os.replace(temporary_prediction, prediction_path)
            atomic_torch_save(
                {
                    "checkpoint_version": 1,
                    "task_key": task_key,
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in result.model.state_dict().items()
                    },
                    "normalizers": normalizer_payload(normalizers),
                    "architecture": config["architecture"],
                    "view_definition": view,
                    "geometry_training_condition": config["training_geometry"],
                    "grid_condition": grid,
                    "split_regime": split_id,
                    "test_fold": fold,
                    "validation_fold": validation_fold,
                    "seed": task_seed,
                    "crop_classes": list(range(1, 19)),
                    "input_fingerprints": input_fingerprints,
                },
                model_path,
            )
            checkpoint = {
                "checkpoint_version": 1,
                "task_position": task_position,
                "task_key": task_key,
                "split_regime": split_id,
                "fold_column": fold_column,
                "test_fold": fold,
                "validation_fold": validation_fold,
                "grid_condition": grid,
                "view": view_name,
                "seed": task_seed,
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "test_samples": len(test_indices),
                "best_epoch": result.best_epoch,
                "epochs_ran": len(result.history),
                "best_validation_macro_f1": result.best_validation_macro_f1,
                "training_seconds": training_seconds,
                "history": result.history,
                "prediction_path": portable(prediction_path),
                "prediction_bytes": prediction_path.stat().st_size,
                "prediction_sha256": sha256_file(prediction_path),
                "model_path": portable(model_path),
                "model_bytes": model_path.stat().st_size,
                "model_sha256": sha256_file(model_path),
                "input_fingerprints": input_fingerprints,
            }
            temporary_checkpoint = checkpoint_path.with_suffix(".json.part")
            write_json(temporary_checkpoint, checkpoint)
            os.replace(temporary_checkpoint, checkpoint_path)
            computed += 1
            durations.append(training_seconds)
            detail = (
                f"computed best_epoch={result.best_epoch} "
                f"val_f1={result.best_validation_macro_f1:.4f} seconds={training_seconds:.1f}"
            )
            del result, model, train_arrays, validation_arrays, predictions
            torch.cuda.empty_cache()

        average_seconds = float(np.mean(durations)) if durations else 0.0
        remaining_seconds = average_seconds * (len(tasks) - task_position)
        write_json(
            args.output / "RUN_PROGRESS.json",
            {
                "status": "in_progress" if task_position < len(tasks) else "fits_complete",
                "fit_tasks_complete": task_position,
                "fit_tasks_total": len(tasks),
                "resumed_tasks": resumed,
                "computed_tasks": computed,
                "last_task_key": task_key,
                "mean_task_seconds": average_seconds,
                "estimated_remaining_seconds": remaining_seconds,
                "current_run_wall_seconds": time.perf_counter() - started,
                "input_fingerprints": input_fingerprints,
            },
        )
        print(
            f"TempCNN {task_position:03d}/{len(tasks):03d} {task_key} {detail} "
            f"eta_hours={remaining_seconds / 3600:.2f}",
            flush=True,
        )

    compact_outputs, audit = aggregate_results(args.output, config, samples, labels, tasks)
    summary = pd.read_csv(args.output / "TEMPCNN_OOF_SUMMARY.csv")
    decision_path = args.output / "TEMPCNN_PRIMARY_DECISION.json"
    oracle = summary.loc[
        summary["geometry_condition"].eq(config["training_geometry"])
    ].sort_values("macro_f1", ascending=False)
    decision = {
        "decision_version": 1,
        "status": "tempcnn_primary_complete",
        "experiment_id": config["experiment_id"],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "samples": len(samples),
        "fit_tasks": len(tasks),
        "saved_models": len(list(model_dir.glob("*.pt"))),
        "oof_prediction_rows": int(audit["oof_prediction_rows"]),
        "split_regimes": [value["id"] for value in config["split_regimes"]],
        "grid_conditions": grids,
        "views": list(config["views"]),
        "geometry_conditions": geometries,
        "training_geometry": config["training_geometry"],
        "oof_coverage_all_passed": bool(audit["oof_coverage_all_passed"]),
        "best_oracle_primary_cell": oracle.iloc[0].to_dict(),
        "next_path": "paired_cluster_bootstrap_tempcnn_primary_and_paper_tables",
    }
    write_json(decision_path, decision)
    compact_outputs.append(decision_path)
    progress = json.loads((args.output / "RUN_PROGRESS.json").read_text(encoding="utf-8"))
    progress.update(status="completed", oof_prediction_rows=int(audit["oof_prediction_rows"]))
    write_json(args.output / "RUN_PROGRESS.json", progress)

    model_outputs = sorted(model_dir.glob("*.pt"))
    prediction_outputs = sorted(prediction_dir.glob("*.npz"))
    checkpoint_outputs = sorted(checkpoint_dir.glob("*.json"))
    inputs = [
        args.config,
        features_path,
        presence_path,
        samples_path,
        core_path,
        preparation_path,
        Path(__file__),
        *contract_paths,
    ]
    write_json(
        args.output / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed",
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in inputs
            ],
            "artifacts": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in compact_outputs
                + model_outputs
                + prediction_outputs
                + checkpoint_outputs
            ],
        },
    )
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
