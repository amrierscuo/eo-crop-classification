"""Run the frozen GPU smoke test for the Direction 1 TempCNN primary model."""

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
import torch

from direction1_rf_screen import classification_metrics
from direction1_tempcnn import (
    FeatureFusionTempCNN,
    SingleTempCNN,
    predict_model,
    prepare_branch,
    seed_everything,
    train_model,
)
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_tempcnn_primary_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_smoke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify_contracts(config: dict[str, Any]) -> list[Path]:
    paths = []
    for contract in config["input_contracts"]:
        path = PROJECT_ROOT / contract["path"]
        if not path.is_file() or sha256_file(path) != contract["sha256"]:
            raise RuntimeError(f"TempCNN input contract failed: {path}")
        paths.append(path)
    return paths


def prepared_arrays(
    features: np.ndarray,
    presence: np.ndarray,
    indices: np.ndarray,
    geometry_index: int,
    grid_index: int,
    view: dict[str, Any],
    normalizers: dict[str, tuple[np.ndarray, np.ndarray]] | None,
) -> tuple[list[np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    fitted: dict[str, tuple[np.ndarray, np.ndarray]] = {} if normalizers is None else normalizers
    if view["model"] == "single_encoder":
        array, normalizer = prepare_branch(
            features,
            presence,
            indices,
            geometry_index,
            grid_index,
            view,
            None if normalizers is None else fitted["single"],
        )
        fitted["single"] = normalizer
        return [array], fitted
    arrays = []
    for branch_name in ("s2", "s1"):
        array, normalizer = prepare_branch(
            features,
            presence,
            indices,
            geometry_index,
            grid_index,
            view["branches"][branch_name],
            None if normalizers is None else fitted[branch_name],
        )
        fitted[branch_name] = normalizer
        arrays.append(array)
    return arrays, fitted


def build_model(view: dict[str, Any], arrays: list[np.ndarray], architecture: dict[str, Any]) -> torch.nn.Module:
    if view["model"] == "single_encoder":
        return SingleTempCNN(arrays[0].shape[2], architecture)
    return FeatureFusionTempCNN(arrays[0].shape[2], arrays[1].shape[2], architecture)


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
    smoke = config["smoke"]
    split = next(value for value in config["split_regimes"] if value["id"] == smoke["split_regime"])
    fold_column = split["fold_column"]
    test_fold = int(smoke["outer_fold"])
    validation_fold = test_fold % 5 + 1
    train_indices = np.flatnonzero(
        ~samples[fold_column].isin([test_fold, validation_fold]).to_numpy()
    )
    validation_indices = np.flatnonzero(samples[fold_column].eq(validation_fold).to_numpy())
    test_indices = np.flatnonzero(samples[fold_column].eq(test_fold).to_numpy())
    if any(set(labels[indices]) != set(range(1, 19)) for indices in (train_indices, validation_indices, test_indices)):
        raise RuntimeError("Smoke train/validation/test subsets must all contain 18 classes")
    grid_index = config["grid_conditions"].index(smoke["grid_condition"])
    view = config["views"][smoke["view"]]
    seed = int(config["seed"])
    train_arrays, normalizers = prepared_arrays(
        features, presence, train_indices, 0, grid_index, view, None
    )
    validation_arrays, _ = prepared_arrays(
        features, presence, validation_indices, 0, grid_index, view, normalizers
    )
    seed_everything(seed)
    model = build_model(view, train_arrays, config["architecture"])
    optimization = dict(config["optimization"])
    optimization["epochs_maximum"] = int(smoke["epochs_maximum"])
    optimization["early_stopping_patience"] = int(smoke["epochs_maximum"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Frozen TempCNN smoke requires CUDA")
    result = train_model(
        model,
        train_arrays,
        labels[train_indices],
        validation_arrays,
        labels[validation_indices],
        optimization,
        device,
        seed,
    )
    prediction_rows = []
    metric_rows = []
    for geometry_index, geometry in enumerate(config["evaluation_geometries"]):
        test_arrays, _ = prepared_arrays(
            features,
            presence,
            test_indices,
            geometry_index,
            grid_index,
            view,
            normalizers,
        )
        prediction = predict_model(
            result.model, test_arrays, int(optimization["batch_size"]), device
        )
        metric = classification_metrics(labels[test_indices], prediction)
        metric_rows.append(
            {
                "geometry_condition": geometry,
                "macro_f1": metric["macro_f1"],
                "balanced_accuracy": metric["balanced_accuracy"],
            }
        )
        prediction_rows.extend(
            {
                "sample_index": int(sample_index),
                "sample_id": str(samples.iloc[sample_index]["sample_id"]),
                "crop_class": int(labels[sample_index]),
                "geometry_condition": geometry,
                "prediction": int(prediction[position]),
            }
            for position, sample_index in enumerate(test_indices)
        )

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "SMOKE_METRICS.csv"
    predictions_path = args.output / "SMOKE_PREDICTIONS.csv"
    history_path = args.output / "SMOKE_HISTORY.csv"
    checkpoint_path = args.output / "SMOKE_MODEL_STATE.pt"
    decision_path = args.output / "SMOKE_DECISION.json"
    pd.DataFrame.from_records(metric_rows).to_csv(metrics_path, index=False)
    pd.DataFrame.from_records(prediction_rows).to_csv(predictions_path, index=False)
    pd.DataFrame.from_records(result.history).to_csv(history_path, index=False)
    temporary = checkpoint_path.with_suffix(".part.pt")
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in result.model.state_dict().items()},
            "normalizers": normalizers,
            "config_sha256": sha256_file(args.config),
        },
        temporary,
    )
    os.replace(temporary, checkpoint_path)
    decision = {
        "decision_version": 1,
        "status": "smoke_passed",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "split_regime": smoke["split_regime"],
        "grid_condition": smoke["grid_condition"],
        "view": smoke["view"],
        "test_fold": test_fold,
        "validation_fold": validation_fold,
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "best_epoch": result.best_epoch,
        "best_validation_macro_f1": result.best_validation_macro_f1,
        "epochs_ran": len(result.history),
        "all_geometry_predictions_complete": len(prediction_rows)
        == len(test_indices) * len(config["evaluation_geometries"]),
        "next_path": "run_full_fixed_oracle_tempcnn_primary",
    }
    write_json(decision_path, decision)
    inputs = [args.config, features_path, presence_path, samples_path, Path(__file__), *contract_paths]
    outputs = [metrics_path, predictions_path, history_path, checkpoint_path, decision_path]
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
                for path in outputs
            ],
        },
    )
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
