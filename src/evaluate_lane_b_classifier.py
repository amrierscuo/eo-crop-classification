"""Evaluate Lane B feature conditions with fixed splits and seed pairing.

This is intended for a controlled pilot.  It does not recreate the full
BreizhCrops benchmark unless the caller supplies the original feature stack,
splits, and model configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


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


def evaluate(
    feature_paths: dict[str, str | Path],
    labels_path: str | Path,
    *,
    id_column: str,
    label_column: str,
    reference_condition: str,
    seeds: list[int],
    test_size: float,
    trees: int,
) -> dict:
    if reference_condition not in feature_paths:
        raise ValueError(f"Unknown reference condition: {reference_condition}")
    if not seeds:
        raise ValueError("At least one seed is required.")

    labels = pd.read_csv(labels_path)
    if labels[id_column].duplicated().any():
        raise ValueError(f"Duplicate label IDs: {id_column}")
    label_by_id = labels.set_index(id_column)[label_column]

    conditions = {}
    reference_ids = None
    y = None
    for name, path in feature_paths.items():
        ids, features = load_feature_archive(path)
        if reference_ids is None:
            reference_ids = ids
            try:
                y = label_by_id.loc[ids].to_numpy()
            except KeyError as error:
                raise ValueError("Feature IDs are missing from the label table.") from error
        elif not np.array_equal(ids, reference_ids):
            raise ValueError(f"Parcel ID mismatch for condition {name}")
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite feature values for condition {name}")
        conditions[name] = features.reshape(features.shape[0], -1).astype(np.float64) * 1e-4

    assert reference_ids is not None and y is not None
    class_counts = {
        str(int(class_id)): int(count)
        for class_id, count in zip(*np.unique(y, return_counts=True))
    }
    if min(class_counts.values()) < 2:
        raise ValueError("Every class needs at least two parcels for a stratified split.")

    per_seed = []
    for seed in seeds:
        train_indices, test_indices = train_test_split(
            np.arange(len(y)),
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        run = {
            "seed": seed,
            "train_count": int(len(train_indices)),
            "test_count": int(len(test_indices)),
            "conditions": {},
        }
        predictions = {}
        for name, features in conditions.items():
            model = RandomForestClassifier(
                n_estimators=trees,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            )
            model.fit(features[train_indices], y[train_indices])
            prediction = model.predict(features[test_indices])
            predictions[name] = prediction
            run["conditions"][name] = compute_metrics(y[test_indices], prediction)
            run["conditions"][name]["prediction_sha256"] = hashlib.sha256(
                np.ascontiguousarray(prediction).view(np.uint8)
            ).hexdigest()
        reference_prediction = predictions[reference_condition]
        for name, prediction in predictions.items():
            run["conditions"][name]["prediction_disagreement_fraction_vs_reference"] = (
                float(np.mean(prediction != reference_prediction))
            )
        per_seed.append(run)

    condition_summary = {}
    for name in conditions:
        condition_summary[name] = {
            metric: summarize_values(
                [run["conditions"][name][metric] for run in per_seed]
            )
            for metric in METRICS
        }

    paired_deltas = {}
    for name in conditions:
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
        "scope": "exploratory Lane B pilot; not the historical BreizhCrops benchmark",
        "classifier": "RandomForestClassifier",
        "classifier_parameters": {
            "n_estimators": trees,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "n_jobs": 1,
        },
        "feature_scale": 0.0001,
        "parcel_count": int(len(y)),
        "class_counts": class_counts,
        "seeds": seeds,
        "test_size": test_size,
        "reference_condition": reference_condition,
        "condition_summary": condition_summary,
        "paired_deltas": paired_deltas,
        "per_seed": per_seed,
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
    result.add_argument("--labels", required=True)
    result.add_argument("--id-column", default="parcel_id")
    result.add_argument("--label-column", default="class_id")
    result.add_argument("--reference-condition", required=True)
    result.add_argument("--seeds", nargs="+", type=int, required=True)
    result.add_argument("--test-size", type=float, default=0.30)
    result.add_argument("--trees", type=int, default=300)
    result.add_argument("--output", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    feature_paths = dict(args.feature)
    if len(feature_paths) != len(args.feature):
        raise ValueError("Feature condition names must be unique.")
    report = evaluate(
        feature_paths,
        args.labels,
        id_column=args.id_column,
        label_column=args.label_column,
        reference_condition=args.reference_condition,
        seeds=args.seeds,
        test_size=args.test_size,
        trees=args.trees,
    )
    payload = json.dumps(report, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
