"""Spatially grouped Random Forest evaluation for Lane B v2.

Each seed defines stratified group folds over fixed parcel-centroid blocks.
Fold assignments can be generated deterministically or loaded from a frozen
registry. Every parcel receives one out-of-fold prediction per seed. Missing
cloud-masked values are imputed with medians fitted on the training fold only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

from lane_b_split_registry import (
    load_registry,
    registry_fold_indices,
    spatial_groups,
    validate_registry,
)


METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa")


def load_feature_archive(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        ids = archive["ids"]
        features = archive["features"]
    if features.ndim != 3:
        raise ValueError(f"Expected N x T x B features in {path}, got {features.shape}")
    return ids, features


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def per_class_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray
) -> dict[str, dict[str, float | int]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    return {
        str(int(class_id)): {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, class_id in enumerate(classes)
    }


def summarize_values(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def bootstrap_mean_interval(
    values: list[float], *, iterations: int = 10_000, seed: int = 20260811
) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    draws = generator.choice(array, size=(iterations, len(array)), replace=True).mean(axis=1)
    return [float(value) for value in np.percentile(draws, [2.5, 97.5])]


def train_median_impute(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    medians = np.nanmedian(train, axis=0)
    if np.isnan(medians).any():
        missing = np.flatnonzero(np.isnan(medians)).tolist()
        raise ValueError(f"Training fold has all-missing feature columns: {missing}")
    return (
        np.where(np.isnan(train), medians, train),
        np.where(np.isnan(test), medians, test),
        medians,
    )


def evaluate(
    feature_paths: dict[str, str | Path],
    parcels_path: str | Path,
    *,
    id_column: str,
    label_column: str,
    reference_condition: str,
    seeds: list[int] | None,
    folds: int | None,
    block_size_metres: float | None,
    minimum_class_count: int,
    trees: int,
    group_crs: str | None = None,
    split_registry: dict | None = None,
) -> dict:
    if reference_condition not in feature_paths:
        raise ValueError(f"Unknown reference condition: {reference_condition}")
    parcels = gpd.read_file(parcels_path)
    if parcels[id_column].duplicated().any():
        raise ValueError(f"Duplicate parcel IDs: {id_column}")
    labels = parcels.set_index(id_column)[label_column]
    geometry = parcels.set_index(id_column).geometry

    reference_ids = None
    features_by_condition = {}
    for name, path in feature_paths.items():
        ids, features = load_feature_archive(path)
        if reference_ids is None:
            reference_ids = ids
        elif not np.array_equal(ids, reference_ids):
            raise ValueError(f"Parcel ID mismatch for condition {name}")
        features_by_condition[name] = (
            features.reshape(features.shape[0], -1).astype(np.float64) * 1e-4
        )
    assert reference_ids is not None

    try:
        y_all = labels.loc[reference_ids].to_numpy()
        ordered_geometry = geometry.loc[reference_ids]
    except KeyError as error:
        raise ValueError("Feature IDs are missing from the parcel layer.") from error
    counts_all = pd.Series(y_all).value_counts().sort_index()
    included_classes = counts_all[counts_all >= minimum_class_count].index.to_numpy()
    included = np.isin(y_all, included_classes)
    excluded_classes = counts_all[counts_all < minimum_class_count]
    y = y_all[included]
    ids = reference_ids[included]
    filtered_parcels = gpd.GeoDataFrame(
        {id_column: ids, label_column: y},
        geometry=ordered_geometry.loc[ids].to_numpy(),
        crs=parcels.crs,
    )
    if split_registry is not None:
        registry_minimum = int(split_registry["minimum_class_count"])
        if minimum_class_count != registry_minimum:
            raise ValueError(
                "Minimum class count differs from the frozen split registry."
            )
        registry_crs = str(split_registry["group_crs"])
        registry_block_size = float(split_registry["block_size_metres"])
        if group_crs is not None and group_crs != registry_crs:
            raise ValueError("Group CRS differs from the frozen split registry.")
        if (
            block_size_metres is not None
            and float(block_size_metres) != registry_block_size
        ):
            raise ValueError("Block size differs from the frozen split registry.")
        group_crs = registry_crs
        block_size_metres = registry_block_size
        seeds = [int(seed) for seed in split_registry["seeds"]]
        folds = int(split_registry["fold_count"])
    else:
        if seeds is None:
            raise ValueError("Seeds are required when no split registry is supplied.")
        folds = 5 if folds is None else folds
        block_size_metres = 2000.0 if block_size_metres is None else block_size_metres
        group_crs = "EPSG:2154" if group_crs is None else group_crs

    assert seeds is not None
    assert folds is not None
    assert block_size_metres is not None
    assert group_crs is not None
    groups = spatial_groups(filtered_parcels, block_size_metres, group_crs)
    if split_registry is not None:
        validate_registry(split_registry, ids, y, filtered_parcels, groups)
    class_counts = {
        str(int(class_id)): int(count)
        for class_id, count in zip(*np.unique(y, return_counts=True))
    }
    condition_arrays = {
        name: values[included] for name, values in features_by_condition.items()
    }

    per_seed = []
    for seed in seeds:
        if split_registry is None:
            splitter = StratifiedGroupKFold(
                n_splits=folds, shuffle=True, random_state=seed
            )
            fold_indices = list(splitter.split(np.zeros(len(y)), y, groups))
        else:
            fold_indices = registry_fold_indices(split_registry, seed)
        predictions = {
            name: np.full(len(y), -1, dtype=y.dtype) for name in condition_arrays
        }
        fold_reports = []
        for fold_index, (train_indices, test_indices) in enumerate(fold_indices):
            train_groups = set(groups[train_indices])
            test_groups = set(groups[test_indices])
            if train_groups & test_groups:
                raise RuntimeError("Spatial group leakage between train and test.")
            fold_report = {
                "fold": fold_index,
                "train_count": int(len(train_indices)),
                "test_count": int(len(test_indices)),
                "train_group_count": int(len(train_groups)),
                "test_group_count": int(len(test_groups)),
                "test_id_sha256": hashlib.sha256(
                    np.ascontiguousarray(ids[test_indices]).view(np.uint8)
                ).hexdigest(),
            }
            for name, values in condition_arrays.items():
                train, test, _ = train_median_impute(
                    values[train_indices], values[test_indices]
                )
                model = RandomForestClassifier(
                    n_estimators=trees,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=seed * 100 + fold_index,
                    n_jobs=1,
                )
                model.fit(train, y[train_indices])
                predictions[name][test_indices] = model.predict(test)
            fold_reports.append(fold_report)

        run = {"seed": seed, "folds": fold_reports, "conditions": {}}
        reference_prediction = predictions[reference_condition]
        for name, prediction in predictions.items():
            if np.any(prediction < 0):
                raise RuntimeError(f"Missing out-of-fold predictions for {name}")
            run["conditions"][name] = compute_metrics(y, prediction)
            run["conditions"][name]["per_class"] = per_class_metrics(
                y, prediction, included_classes
            )
            run["conditions"][name]["prediction_disagreement_fraction_vs_reference"] = (
                float(np.mean(prediction != reference_prediction))
            )
            run["conditions"][name]["prediction_sha256"] = hashlib.sha256(
                np.ascontiguousarray(prediction).view(np.uint8)
            ).hexdigest()
        per_seed.append(run)

    condition_summary = {}
    for name in condition_arrays:
        summary = {
            metric: summarize_values(
                [run["conditions"][name][metric] for run in per_seed]
            )
            for metric in METRICS
        }
        summary["per_class"] = {}
        for class_id in included_classes:
            key = str(int(class_id))
            summary["per_class"][key] = {
                metric: summarize_values(
                    [
                        run["conditions"][name]["per_class"][key][metric]
                        for run in per_seed
                    ]
                )
                for metric in ("precision", "recall", "f1")
            }
            summary["per_class"][key]["support"] = int(
                per_seed[0]["conditions"][name]["per_class"][key]["support"]
            )
        condition_summary[name] = summary
    paired_deltas = {}
    for name in condition_arrays:
        if name == reference_condition:
            continue
        metric_deltas = {}
        for metric in METRICS:
            values = [
                run["conditions"][name][metric]
                - run["conditions"][reference_condition][metric]
                for run in per_seed
            ]
            metric_deltas[metric] = summarize_values(values)
            metric_deltas[metric]["bootstrap_95pct_interval_for_mean"] = (
                bootstrap_mean_interval(values)
            )
        disagreements = [
            run["conditions"][name][
                "prediction_disagreement_fraction_vs_reference"
            ]
            for run in per_seed
        ]
        paired_deltas[name] = {
            "effect_definition": f"{name} minus {reference_condition}",
            "metrics": metric_deltas,
            "prediction_disagreement_fraction": summarize_values(disagreements),
        }

    return {
        "status": "completed",
        "version": "lane_b_v2_spatial_group_cv",
        "scope": "expanded controlled Lane B experiment; not the historical benchmark",
        "classifier": "RandomForestClassifier",
        "classifier_parameters": {
            "n_estimators": trees,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "n_jobs": 1,
        },
        "feature_scale": 0.0001,
        "imputation": "per-feature median fitted on each training fold only",
        "spatial_group_crs": group_crs,
        "spatial_block_size_metres": block_size_metres,
        "spatial_group_count": int(len(np.unique(groups))),
        "folds": folds,
        "seeds": seeds,
        "reference_condition": reference_condition,
        "source_parcel_count": int(len(y_all)),
        "evaluated_parcel_count": int(len(y)),
        "minimum_class_count": minimum_class_count,
        "included_class_counts": class_counts,
        "excluded_class_counts": {
            str(int(class_id)): int(count)
            for class_id, count in excluded_classes.items()
        },
        "condition_summary": condition_summary,
        "paired_deltas": paired_deltas,
        "per_seed": per_seed,
        "split_source": (
            {
                "kind": "frozen_registry",
                "version": split_registry["version"],
                "parcel_ids_sha256": split_registry["parcel_ids_sha256"],
                "labels_sha256": split_registry["labels_sha256"],
                "groups_sha256": split_registry["groups_sha256"],
                "geometry_sha256": split_registry["geometry_sha256"],
            }
            if split_registry is not None
            else {"kind": "generated_from_declared_seeds"}
        ),
    }


def parse_feature(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH for --feature.")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("Use non-empty NAME=PATH for --feature.")
    return name, path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--feature", action="append", type=parse_feature, required=True)
    result.add_argument("--parcels", required=True)
    result.add_argument("--id-column", default="parcel_id")
    result.add_argument("--label-column", default="class_id")
    result.add_argument("--reference-condition", required=True)
    result.add_argument("--seeds", nargs="+", type=int)
    result.add_argument("--folds", type=int)
    result.add_argument("--group-crs")
    result.add_argument("--block-size-metres", type=float)
    result.add_argument("--split-registry")
    result.add_argument("--minimum-class-count", type=int, default=10)
    result.add_argument("--trees", type=int, default=250)
    result.add_argument("--output", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    feature_paths = dict(args.feature)
    if len(feature_paths) != len(args.feature):
        raise ValueError("Feature condition names must be unique.")
    registry = load_registry(args.split_registry) if args.split_registry else None
    if registry is not None and args.seeds is not None:
        if args.seeds != registry["seeds"]:
            raise ValueError("--seeds differs from the frozen split registry.")
    report = evaluate(
        feature_paths,
        args.parcels,
        id_column=args.id_column,
        label_column=args.label_column,
        reference_condition=args.reference_condition,
        seeds=args.seeds,
        folds=args.folds,
        block_size_metres=args.block_size_metres,
        minimum_class_count=args.minimum_class_count,
        trees=args.trees,
        group_crs=args.group_crs,
        split_registry=registry,
    )
    payload = json.dumps(report, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
