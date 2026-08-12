"""Build and execute a deterministic end-to-end smoke test for the inference CLI."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "direction1_inference_tool_v1.json"
MATRIX_ROOT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "model_matrix"
OUTPUT_ROOT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "inference_tool_smoke"


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Inference smoke input contract failed: {path}")


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    smoke = config["smoke_source"]
    matrix_manifest = MATRIX_ROOT / "RUN_MANIFEST.json"
    features_path = MATRIX_ROOT / "FEATURES.npy"
    presence_path = MATRIX_ROOT / "PRESENCE.npy"
    sample_index_path = MATRIX_ROOT / "SAMPLE_INDEX.csv"
    verify(matrix_manifest, smoke["model_matrix_manifest_sha256"])
    verify(features_path, smoke["features_sha256"])
    verify(presence_path, smoke["presence_sha256"])
    verify(sample_index_path, smoke["sample_index_sha256"])
    features = np.load(features_path, mmap_mode="r")
    presence = np.load(presence_path, mmap_mode="r")
    samples = pd.read_csv(sample_index_path)
    indices = np.asarray(smoke["sample_indices"], dtype=np.int64)
    selected_features = np.asarray(
        features[indices, int(smoke["geometry_index"]), int(smoke["grid_index"])],
        dtype=np.float32,
    )
    selected_presence = np.asarray(presence[indices], dtype=np.uint8)
    selected_ids = samples.iloc[indices]["sample_id"].astype(str).to_numpy(dtype=str)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    input_path = OUTPUT_ROOT / "SMOKE_INPUT.npz"
    temporary_input = OUTPUT_ROOT / "SMOKE_INPUT.part.npz"
    np.savez_compressed(
        temporary_input,
        features=selected_features,
        presence=selected_presence,
        sample_id=selected_ids,
    )
    os.replace(temporary_input, input_path)
    prediction_a = OUTPUT_ROOT / "SMOKE_PREDICTIONS_A.csv"
    prediction_b = OUTPUT_ROOT / "SMOKE_PREDICTIONS_B.csv"
    manifest_a = OUTPUT_ROOT / "SMOKE_PREDICTIONS_A.manifest.json"
    manifest_b = OUTPUT_ROOT / "SMOKE_PREDICTIONS_B.manifest.json"
    prediction_gpu = OUTPUT_ROOT / "SMOKE_PREDICTIONS_GPU.csv"
    manifest_gpu = OUTPUT_ROOT / "SMOKE_PREDICTIONS_GPU.manifest.json"
    runner = PROJECT_ROOT / "src" / "predict_direction1_tempcnn.py"
    for prediction, manifest in ((prediction_a, manifest_a), (prediction_b, manifest_b)):
        subprocess.run(
            [
                sys.executable,
                str(runner),
                str(input_path),
                "--output",
                str(prediction),
                "--manifest",
                str(manifest),
                "--device",
                "cpu",
                "--batch-size",
                "3",
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    gpu_checked = torch.cuda.is_available()
    if gpu_checked:
        subprocess.run(
            [
                sys.executable,
                str(runner),
                str(input_path),
                "--output",
                str(prediction_gpu),
                "--manifest",
                str(manifest_gpu),
                "--device",
                "cuda",
                "--batch-size",
                "3",
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    result = pd.read_csv(prediction_a)
    probability_columns = [f"probability_class_{class_id}" for class_id in range(1, 19)]
    probability_sums = result[probability_columns].sum(axis=1).to_numpy()
    manifest_payload = json.loads(manifest_a.read_text(encoding="utf-8"))
    gpu_probability_absolute_tolerance = 2e-4
    gpu_class_identical = None
    gpu_probability_maximum_absolute_difference = None
    if gpu_checked:
        gpu_result = pd.read_csv(prediction_gpu)
        gpu_class_identical = bool(
            result["predicted_class"].equals(gpu_result["predicted_class"])
        )
        gpu_probability_maximum_absolute_difference = float(
            np.max(
                np.abs(
                    result[probability_columns].to_numpy()
                    - gpu_result[probability_columns].to_numpy()
                )
            )
        )
    audit = {
        "audit_version": 1,
        "status": "verified",
        "tool_id": config["tool_id"],
        "samples": len(result),
        "input_shape": list(selected_features.shape),
        "presence_shape": list(selected_presence.shape),
        "output_columns": len(result.columns),
        "probability_columns": len(probability_columns),
        "probability_sum_minimum": float(probability_sums.min()),
        "probability_sum_maximum": float(probability_sums.max()),
        "predicted_classes_valid": bool(result["predicted_class"].between(1, 18).all()),
        "confidence_valid": bool(result["confidence"].between(0, 1).all()),
        "fold_vote_agreement_valid": bool(result["fold_vote_agreement"].between(0, 1).all()),
        "repeat_csv_byte_identical": sha256_file(prediction_a) == sha256_file(prediction_b),
        "models_loaded": len(manifest_payload["ensemble"]["models"]),
        "device": manifest_payload["device"],
        "gpu_parity_checked": gpu_checked,
        "gpu_predicted_classes_identical": gpu_class_identical,
        "gpu_probability_maximum_absolute_difference": gpu_probability_maximum_absolute_difference,
        "gpu_probability_absolute_tolerance": gpu_probability_absolute_tolerance,
        "errors": [],
    }
    if not all(
        [
            audit["samples"] == len(indices),
            audit["output_columns"] == 25,
            audit["probability_columns"] == 18,
            np.allclose(probability_sums, 1.0, atol=2e-7),
            audit["predicted_classes_valid"],
            audit["confidence_valid"],
            audit["fold_vote_agreement_valid"],
            audit["repeat_csv_byte_identical"],
            audit["models_loaded"] == 5,
            audit["device"] == "cpu",
            not gpu_checked or gpu_class_identical,
            not gpu_checked
            or gpu_probability_maximum_absolute_difference < gpu_probability_absolute_tolerance,
        ]
    ):
        audit["status"] = "failed"
        raise RuntimeError(json.dumps(audit, indent=2))
    audit_path = OUTPUT_ROOT / "SMOKE_AUDIT.json"
    write_json(audit_path, audit)
    inputs = [
        CONFIG_PATH,
        matrix_manifest,
        features_path,
        presence_path,
        sample_index_path,
        PROJECT_ROOT / "src" / "direction1_inference.py",
        runner,
        Path(__file__),
    ]
    outputs = [input_path, prediction_a, prediction_b, manifest_a, manifest_b, audit_path]
    if gpu_checked:
        outputs.extend([prediction_gpu, manifest_gpu])
    write_json(
        OUTPUT_ROOT / "RUN_MANIFEST.json",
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
