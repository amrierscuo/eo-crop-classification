"""Train and evaluate the reproducible Rwanda boundary-segmentation study."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.features import shapes
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from direction2_core import (
    BOUNDARY_CLASS,
    FTWRwandaDataset,
    IGNORE_LABEL,
    bootstrap_mean_ci,
    boundary_metrics,
    estimate_pos_weight,
    fuse_teacher_and_boundary,
    load_ftw_teacher,
    make_boundary_model,
    masked_boundary_loss,
    object_core_metrics,
    runtime_record,
    seed_everything,
    semantic_to_instances,
    sha256_file,
    tile_boundary_metrics,
    write_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_relative(path: Path) -> str:
    """Return a portable POSIX path when the artifact lives inside the project."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def read_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def device_for_run() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("Direction 2 full and smoke profiles require a CUDA GPU")
    return torch.device("cuda:0")


def teacher_cache(
    dataset: FTWRwandaDataset,
    model: torch.nn.Module,
    device: torch.device,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    output: dict[str, np.ndarray] = {}
    for index in range(len(dataset)):
        sample = dataset[index]
        aoi_id = str(sample["aoi_id"])
        cache_path = cache_dir / f"{aoi_id}.npz"
        if cache_path.exists():
            with np.load(cache_path) as saved:
                probabilities = saved["probabilities"].astype(np.float32)
        else:
            image = sample["image"].unsqueeze(0).to(device)
            with torch.inference_mode():
                probabilities = torch.softmax(model(image), dim=1)[0].cpu().numpy()
            np.savez_compressed(cache_path, probabilities=probabilities.astype(np.float16))
        output[aoi_id] = probabilities
    return output


def metrics_from_semantic_prediction(
    sample: dict[str, object],
    predicted_semantic: np.ndarray,
    experiment_id: str,
    object_settings: dict[str, object],
) -> dict[str, object]:
    semantic = sample["semantic"].numpy()
    valid = semantic != IGNORE_LABEL
    truth_boundary = semantic == BOUNDARY_CLASS
    predicted_boundary = predicted_semantic == BOUNDARY_CLASS
    row: dict[str, object] = {
        "experiment_id": experiment_id,
        "aoi_id": str(sample["aoi_id"]),
        "split": str(sample["split"]),
        "valid_pixels": int(valid.sum()),
    }
    for tolerance in [0, 1, 2]:
        metrics = boundary_metrics(truth_boundary, predicted_boundary, valid, tolerance)
        row.update({f"boundary_{key}_tol{tolerance}": value for key, value in metrics.items()})
    row.update(
        object_core_metrics(
            sample["instance"].numpy(),
            semantic,
            predicted_semantic,
            minimum_area_pixels=int(object_settings["polygon_min_area_pixels"]),
            match_iou=float(object_settings["polygon_match_iou"]),
        )
    )
    return row


def evaluate_teacher(
    dataset: FTWRwandaDataset,
    probabilities: dict[str, np.ndarray],
    experiment_id: str,
    object_settings: dict[str, object],
) -> list[dict[str, object]]:
    rows = []
    for index in range(len(dataset)):
        sample = dataset[index]
        aoi_id = str(sample["aoi_id"])
        prediction = np.argmax(probabilities[aoi_id], axis=0).astype(np.uint8)
        rows.append(metrics_from_semantic_prediction(sample, prediction, experiment_id, object_settings))
    return rows


def predict_boundary(
    dataset: FTWRwandaDataset,
    model: torch.nn.Module,
    device: torch.device,
) -> dict[str, np.ndarray]:
    output = {}
    model.eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            sample = dataset[index]
            logits = model(sample["image"].unsqueeze(0).to(device))[0, 0]
            output[str(sample["aoi_id"])] = torch.sigmoid(logits).cpu().numpy()
    return output


def select_threshold(
    dataset: FTWRwandaDataset,
    probabilities: dict[str, np.ndarray],
    thresholds: list[float],
) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in thresholds:
        for index in range(len(dataset)):
            sample = dataset[index]
            aoi_id = str(sample["aoi_id"])
            row = tile_boundary_metrics(sample["semantic"].numpy(), probabilities[aoi_id], threshold)
            row.update({"aoi_id": aoi_id, "threshold": threshold})
            rows.append(row)
    table = pd.DataFrame(rows)
    ranking = (
        table.groupby("threshold", as_index=False)["boundary_f1_tol1"]
        .mean()
        .sort_values(["boundary_f1_tol1", "threshold"], ascending=[False, True])
    )
    return float(ranking.iloc[0]["threshold"]), table


def evaluate_boundary_only(
    dataset: FTWRwandaDataset,
    probabilities: dict[str, np.ndarray],
    threshold: float,
    experiment_id: str,
) -> list[dict[str, object]]:
    rows = []
    for index in range(len(dataset)):
        sample = dataset[index]
        aoi_id = str(sample["aoi_id"])
        row = tile_boundary_metrics(sample["semantic"].numpy(), probabilities[aoi_id], threshold)
        row.update(
            {
                "experiment_id": experiment_id,
                "aoi_id": aoi_id,
                "split": str(sample["split"]),
                "object_metrics_applicable": False,
            }
        )
        rows.append(row)
    return rows


def evaluate_fusion(
    dataset: FTWRwandaDataset,
    teacher_probabilities: dict[str, np.ndarray],
    boundary_probabilities: dict[str, np.ndarray],
    experiment_id: str,
    object_settings: dict[str, object],
    decision_threshold: float,
    output_dir: Path | None = None,
) -> list[dict[str, object]]:
    rows = []
    for index in range(len(dataset)):
        sample = dataset[index]
        aoi_id = str(sample["aoi_id"])
        fused = fuse_teacher_and_boundary(
            teacher_probabilities[aoi_id],
            boundary_probabilities[aoi_id],
            decision_threshold=decision_threshold,
        )
        prediction = np.argmax(fused, axis=0).astype(np.uint8)
        rows.append(metrics_from_semantic_prediction(sample, prediction, experiment_id, object_settings))
        if output_dir is not None:
            export_predictions(dataset.root, aoi_id, fused, prediction, output_dir)
    return rows


def export_predictions(
    data_root: Path,
    aoi_id: str,
    probabilities: np.ndarray,
    semantic: np.ndarray,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = data_root / "label_masks" / "semantic_3class" / f"{aoi_id}.tif"
    with rasterio.open(reference_path) as reference:
        profile = reference.profile.copy()
    probability_profile = profile.copy()
    probability_profile.update(count=3, dtype="float32", nodata=None, compress="deflate", predictor=3)
    with rasterio.open(output_dir / f"{aoi_id}_probabilities.tif", "w", **probability_profile) as destination:
        destination.write(probabilities.astype(np.float32))
    semantic_profile = profile.copy()
    semantic_profile.update(count=1, dtype="uint8", nodata=255, compress="deflate", predictor=2)
    with rasterio.open(output_dir / f"{aoi_id}_semantic.tif", "w", **semantic_profile) as destination:
        destination.write(semantic.astype(np.uint8), 1)
    instance = semantic_to_instances(semantic)
    instance_profile = profile.copy()
    instance_profile.update(count=1, dtype="int32", nodata=0, compress="deflate", predictor=2)
    with rasterio.open(output_dir / f"{aoi_id}_instances.tif", "w", **instance_profile) as destination:
        destination.write(instance.astype(np.int32), 1)
    pixel_counts = np.bincount(instance.ravel())
    features = []
    for geometry, value in shapes(
        instance.astype(np.int32), mask=instance > 0, transform=profile["transform"]
    ):
        instance_id = int(value)
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "aoi_id": aoi_id,
                    "instance_id": instance_id,
                    "pixel_count": int(pixel_counts[instance_id]),
                },
            }
        )
    write_json(
        output_dir / f"{aoi_id}_instances.geojson",
        {
            "type": "FeatureCollection",
            "name": f"direction2_{aoi_id}_instances",
            "crs": {
                "type": "name",
                "properties": {"name": profile["crs"].to_string()},
            },
            "features": features,
        },
    )


def train_boundary_model(
    experiment: dict[str, object],
    data_root: Path,
    settings: dict[str, object],
    device: torch.device,
    seed: int,
    output_dir: Path,
    max_epochs: int,
    force: bool,
) -> tuple[torch.nn.Module, float, pd.DataFrame, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_boundary_model.pt"
    history_path = output_dir / "training_history.csv"
    temporal_mode = str(experiment["temporal_mode"])
    train_dataset = FTWRwandaDataset(data_root, "train", temporal_mode, augment=True, seed=seed)
    validation_dataset = FTWRwandaDataset(data_root, "val", temporal_mode, augment=False, seed=seed)
    model = make_boundary_model(train_dataset.in_channels, str(experiment["encoder"])).to(device)

    if checkpoint_path.exists() and not force:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state"], strict=True)
        history = pd.read_csv(history_path)
        return model, float(payload["threshold"]), history, float(payload["pos_weight"])

    pos_weight = estimate_pos_weight(FTWRwandaDataset(data_root, "train", temporal_mode, augment=False, seed=seed))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=True,
        num_workers=int(settings["num_workers"]),
        generator=generator,
        pin_memory=True,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(settings["mixed_precision"]))
    history_rows = []
    best_score = -math.inf
    best_payload = None
    patience = 0
    thresholds = [float(value) for value in settings["thresholds"]]
    started = time.perf_counter()

    for epoch in range(max_epochs):
        train_dataset.set_epoch(epoch)
        model.train()
        losses = []
        bce_losses = []
        dice_losses = []
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["boundary_target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(settings["mixed_precision"])):
                logits = model(image)
                loss, components = masked_boundary_loss(logits, target, pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            bce_losses.append(components["bce"])
            dice_losses.append(components["dice_loss"])
        scheduler.step()
        validation_probabilities = predict_boundary(validation_dataset, model, device)
        threshold, threshold_table = select_threshold(validation_dataset, validation_probabilities, thresholds)
        validation_score = float(
            threshold_table.loc[threshold_table["threshold"] == threshold, "boundary_f1_tol1"].mean()
        )
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "train_bce": float(np.mean(bce_losses)),
                "train_dice_loss": float(np.mean(dice_losses)),
                "val_boundary_f1_tol1": validation_score,
                "selected_threshold": threshold,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        print(
            f"{experiment['id']} epoch {epoch + 1:03d}/{max_epochs}: "
            f"loss={np.mean(losses):.4f}, val_F1@1={validation_score:.4f}, t={threshold:.2f}"
        )
        if validation_score > best_score + 1e-6:
            best_score = validation_score
            patience = 0
            best_payload = {
                "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "experiment": experiment,
                "epoch": epoch + 1,
                "threshold": threshold,
                "pos_weight": pos_weight,
                "val_boundary_f1_tol1": best_score,
                "seed": seed,
            }
            torch.save(best_payload, checkpoint_path)
        else:
            patience += 1
        pd.DataFrame(history_rows).to_csv(history_path, index=False)
        if patience >= int(settings["early_stopping_patience"]):
            print(f"Early stopping after {epoch + 1} epochs")
            break
    if best_payload is None:
        raise RuntimeError("Training failed to produce a checkpoint")
    model.load_state_dict(best_payload["model_state"], strict=True)
    return model, float(best_payload["threshold"]), pd.DataFrame(history_rows), pos_weight


def summarize_metrics(table: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    metrics = [
        "boundary_precision_tol0",
        "boundary_recall_tol0",
        "boundary_f1_tol0",
        "boundary_iou_tol0",
        "boundary_f1_tol1",
        "boundary_f1_tol2",
        "object_precision",
        "object_recall",
        "object_f1",
        "mean_matched_iou",
        "count_error",
    ]
    rows = []
    for experiment_id, subset in table.groupby("experiment_id"):
        row: dict[str, object] = {"experiment_id": experiment_id, "n_tiles": len(subset)}
        for offset, metric in enumerate(metrics):
            if metric not in subset:
                continue
            ci = bootstrap_mean_ci(subset[metric], repetitions, seed + offset)
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_ci_low"] = ci["ci_low"]
            row[f"{metric}_ci_high"] = ci["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/direction2_rwanda_hybrid.json"))
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--output", type=Path, default=Path("notebook_outputs/02_direction"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    seed = int(config["seed"])
    seed_everything(seed)
    device = device_for_run()
    profile_dir = args.output / args.profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(config["data"]["ftw_root"]) / "rwanda"
    audit_path = args.output / "audit" / "DATA_AUDIT.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["valid_fraction"] >= 1 or audit["semantic_classes"]["3"] != "unlabelled_ignore":
        raise RuntimeError("Presence-only audit guard failed")
    class_balance = pd.read_csv(args.output / "audit" / "class_balance.csv")
    background_pixels = int(class_balance.loc[class_balance["class_id"] == 0, "pixels"].iloc[0])
    if background_pixels != int(config["data"]["expected_background_pixels"]):
        raise RuntimeError("Unexpected Rwanda background supervision")

    experiments = {item["id"]: item for item in config["experiments"]}
    teacher_config = experiments["official_ftw_ccby_zero_shot"]
    teacher_checkpoint = Path(teacher_config["checkpoint"])
    actual_checkpoint_hash = sha256_file(teacher_checkpoint)
    if actual_checkpoint_hash != teacher_config["checkpoint_sha256"]:
        raise RuntimeError("FTW checkpoint SHA-256 mismatch")
    teacher = load_ftw_teacher(teacher_checkpoint, device)
    teacher_validation_dataset = FTWRwandaDataset(data_root, "val", "stacked", augment=False, seed=seed)
    teacher_test_dataset = FTWRwandaDataset(data_root, "test", "stacked", augment=False, seed=seed)
    teacher_validation = teacher_cache(
        teacher_validation_dataset, teacher, device, profile_dir / "teacher_cache" / "val"
    )
    teacher_test = teacher_cache(teacher_test_dataset, teacher, device, profile_dir / "teacher_cache" / "test")
    all_rows = evaluate_teacher(
        teacher_test_dataset,
        teacher_test,
        "official_ftw_ccby_zero_shot",
        config["evaluation"],
    )
    teacher_prediction_dir = profile_dir / "predictions" / "official_ftw_ccby_zero_shot"
    for index in range(len(teacher_test_dataset)):
        sample = teacher_test_dataset[index]
        aoi_id = str(sample["aoi_id"])
        probabilities = teacher_test[aoi_id]
        export_predictions(
            teacher_test_dataset.root,
            aoi_id,
            probabilities,
            np.argmax(probabilities, axis=0).astype(np.uint8),
            teacher_prediction_dir,
        )
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    training_settings = dict(config["training"])
    training_settings["thresholds"] = config["evaluation"]["thresholds"]
    max_epochs = 2 if args.profile == "smoke" else int(training_settings["max_epochs"])
    for experiment_id in ["rwanda_boundary_single_date", "rwanda_boundary_two_date"]:
        experiment = experiments[experiment_id]
        experiment_dir = profile_dir / experiment_id
        model, threshold, history, pos_weight = train_boundary_model(
            experiment,
            data_root,
            training_settings,
            device,
            seed,
            experiment_dir,
            max_epochs,
            args.force,
        )
        validation_dataset = FTWRwandaDataset(
            data_root, "val", str(experiment["temporal_mode"]), augment=False, seed=seed
        )
        test_dataset = FTWRwandaDataset(
            data_root, "test", str(experiment["temporal_mode"]), augment=False, seed=seed
        )
        validation_probabilities = predict_boundary(validation_dataset, model, device)
        test_probabilities = predict_boundary(test_dataset, model, device)
        _, threshold_table = select_threshold(
            validation_dataset,
            validation_probabilities,
            [float(value) for value in config["evaluation"]["thresholds"]],
        )
        threshold_table.to_csv(experiment_dir / "validation_thresholds.csv", index=False)
        all_rows.extend(evaluate_boundary_only(test_dataset, test_probabilities, threshold, experiment_id))
        fused_id = f"fused_teacher_plus_{experiment_id}"
        all_rows.extend(
            evaluate_fusion(
                test_dataset,
                teacher_test,
                test_probabilities,
                fused_id,
                config["evaluation"],
                threshold,
                profile_dir / "predictions" / fused_id,
            )
        )
        write_json(
            experiment_dir / "MODEL_RECORD.json",
            {
                "experiment": experiment,
                "selected_threshold": threshold,
                "pos_weight": pos_weight,
                "epochs_completed": int(history["epoch"].max()),
                "best_val_boundary_f1_tol1": float(history["val_boundary_f1_tol1"].max()),
            },
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    per_tile = pd.DataFrame(all_rows)
    per_tile.to_csv(profile_dir / "test_metrics_per_tile.csv", index=False)
    summary = summarize_metrics(
        per_tile,
        int(config["evaluation"]["bootstrap_repetitions"]),
        seed,
    )
    summary.to_csv(profile_dir / "test_metrics_summary.csv", index=False)
    direction1_contract = {
        "contract_version": 1,
        "source_direction": 2,
        "profile": args.profile,
        "crs_policy": "Each raster and GeoJSON preserves the released source transform and EPSG:4326 CRS.",
        "presence_only_policy": "Metrics exclude class 3; raw predictions outside labelled support remain unvalidated.",
        "test_aoi_ids": sorted(per_tile["aoi_id"].astype(str).unique().tolist()),
        "conditions": [
            {
                "id": experiment_id,
                "prediction_directory": project_relative(
                    profile_dir / "predictions" / experiment_id
                ),
                "artifacts_per_tile": [
                    "*_probabilities.tif",
                    "*_semantic.tif",
                    "*_instances.tif",
                    "*_instances.geojson",
                ],
                "metrics": summary.loc[summary["experiment_id"] == experiment_id].to_dict(orient="records")[0],
            }
            for experiment_id in [
                "official_ftw_ccby_zero_shot",
                "fused_teacher_plus_rwanda_boundary_single_date",
                "fused_teacher_plus_rwanda_boundary_two_date",
            ]
        ],
    }
    write_json(profile_dir / "DIRECTION1_INPUT_CONTRACT.json", direction1_contract)
    run_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "config": project_relative(args.config),
        "config_sha256": sha256_file(args.config),
        "data_manifest": project_relative(
            Path(config["data"]["ftw_root"]).parent / "FTW_RWANDA_DATA_MANIFEST.json"
        ),
        "teacher_checkpoint_sha256": actual_checkpoint_hash,
        "runtime": asdict(runtime_record(seed, device)),
        "presence_only_valid_fraction": audit["valid_fraction"],
        "background_supervision_pixels": background_pixels,
        "test_tiles": 7,
        "conclusion_guard": (
            "Metrics describe the seven frozen test tiles and exclude class-3 pixels. "
            "They are not estimates of exhaustive field mapping over Rwanda."
        ),
    }
    write_json(profile_dir / "RUN_MANIFEST.json", run_manifest)
    print(summary.to_string(index=False))
    print(json.dumps(run_manifest, indent=2))


if __name__ == "__main__":
    main()
