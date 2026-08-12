"""Predict crop-class probabilities from parcel-level monthly feature cubes."""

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

from direction1_inference import run_ensemble, select_ensemble_models
from direction1_tempcnn import seed_everything
from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_inference_tool_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with features, presence and optional sample_id")
    parser.add_argument("--output", type=Path, required=True, help="Output prediction CSV")
    parser.add_argument("--manifest", type=Path, help="Output JSON manifest; defaults beside CSV")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split-regime")
    parser.add_argument("--grid-condition")
    parser.add_argument("--view")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Inference-tool input contract failed: {path}")


def choose_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_input(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as bundle:
        required = {"features", "presence"}
        if not required.issubset(bundle.files):
            raise ValueError(f"Input NPZ requires keys {sorted(required)}")
        features = np.asarray(bundle["features"], dtype=np.float32)
        presence = np.asarray(bundle["presence"], dtype=np.uint8)
        if "sample_id" in bundle.files:
            sample_id = np.asarray(bundle["sample_id"]).astype(str)
        else:
            sample_id = np.asarray([f"sample_{index:06d}" for index in range(len(features))])
    if sample_id.ndim != 1 or len(sample_id) != len(features):
        raise ValueError("sample_id must be a one-dimensional array matching features")
    if len(set(sample_id.tolist())) != len(sample_id):
        raise ValueError("sample_id values must be unique")
    return features, presence, sample_id


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    primary_config_path = PROJECT_ROOT / config["primary_config"]["path"]
    verify(primary_config_path, config["primary_config"]["sha256"])
    primary_config = json.loads(primary_config_path.read_text(encoding="utf-8"))
    registry_root = PROJECT_ROOT / config["model_registry"]["root"]
    registry_manifest = registry_root / "RUN_MANIFEST.json"
    registry_index = registry_root / "TEMPCNN_MODEL_INDEX.csv"
    verify(registry_manifest, config["model_registry"]["manifest_sha256"])
    verify(registry_index, config["model_registry"]["index_sha256"])
    default = config["default_ensemble"]
    split_regime = args.split_regime or default["split_regime"]
    grid_condition = args.grid_condition or default["grid_condition"]
    view = args.view or default["view"]
    valid_splits = [value["id"] for value in primary_config["split_regimes"]]
    if split_regime not in valid_splits:
        raise ValueError(f"Unknown split regime: {split_regime}")
    if grid_condition not in primary_config["grid_conditions"]:
        raise ValueError(f"Unknown grid condition: {grid_condition}")
    if view not in primary_config["views"]:
        raise ValueError(f"Unknown view: {view}")
    features, presence, sample_id = load_input(args.input)
    index = pd.read_csv(registry_index)
    models = select_ensemble_models(
        index,
        PROJECT_ROOT,
        split_regime,
        grid_condition,
        view,
        int(default["fold_models"]),
    )
    device = choose_device(args.device)
    seed_everything(int(primary_config["seed"]))
    result = run_ensemble(models, features, presence, args.batch_size, device)
    output = pd.DataFrame(
        {
            "sample_id": sample_id,
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "entropy_nats": result.entropy_nats,
            "normalized_entropy": result.normalized_entropy,
            "fold_vote_agreement": result.fold_vote_agreement,
            "selected_class_probability_std": result.selected_class_probability_std,
        }
    )
    for class_id in range(1, 19):
        output[f"probability_class_{class_id}"] = result.mean_probability[:, class_id - 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(args.output.suffix + ".part")
    output.to_csv(temporary_output, index=False, float_format="%.9g")
    os.replace(temporary_output, args.output)
    manifest_path = args.manifest or args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "manifest_version": 1,
        "status": "completed",
        "tool_id": config["tool_id"],
        "scientific_scope": config["scientific_scope"],
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "ensemble": {
            "split_regime": split_regime,
            "grid_condition": grid_condition,
            "view": view,
            "models": [
                {
                    "test_fold": int(row["test_fold"]),
                    "path": portable(path),
                    "sha256": row["model_sha256"],
                }
                for path, _, row in models
            ],
        },
        "input": {
            "path": portable(args.input),
            "bytes": args.input.stat().st_size,
            "sha256": sha256_file(args.input),
            "samples": len(features),
            "features_shape": list(features.shape),
            "presence_shape": list(presence.shape),
        },
        "output": {
            "path": portable(args.output),
            "bytes": args.output.stat().st_size,
            "sha256": sha256_file(args.output),
            "rows": len(output),
            "probability_sum_minimum": float(result.mean_probability.sum(axis=1).min()),
            "probability_sum_maximum": float(result.mean_probability.sum(axis=1).max()),
        },
        "contracts": [
            {"path": portable(args.config), "sha256": sha256_file(args.config)},
            {"path": portable(primary_config_path), "sha256": sha256_file(primary_config_path)},
            {"path": portable(registry_manifest), "sha256": sha256_file(registry_manifest)},
            {"path": portable(registry_index), "sha256": sha256_file(registry_index)},
        ],
    }
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".part")
    write_json(temporary_manifest, payload)
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
