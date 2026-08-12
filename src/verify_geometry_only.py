"""Verify the strict invariants required by the coordinate-only lane.

This module never reads geometry. It checks that paired feature tensors,
labels, predictions, and probabilities are identical before and after a
synthetic parcel-coordinate translation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def array_digest(array: np.ndarray) -> str:
    """Return a digest that includes dtype, shape, and exact array bytes."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(json.dumps(contiguous.shape).encode("ascii"))
    digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def max_abs_difference(reference: np.ndarray, alternative: np.ndarray) -> float | None:
    """Return the maximum finite absolute difference for numeric arrays."""
    if reference.shape != alternative.shape:
        return None
    if not (
        np.issubdtype(reference.dtype, np.number)
        and np.issubdtype(alternative.dtype, np.number)
    ):
        return None
    left = reference.astype(np.float64, copy=False)
    right = alternative.astype(np.float64, copy=False)
    finite = np.isfinite(left) & np.isfinite(right)
    if not finite.any():
        return 0.0 if np.array_equal(np.isnan(left), np.isnan(right)) else None
    return float(np.max(np.abs(left[finite] - right[finite])))


def compare_arrays(
    name: str, reference: np.ndarray, alternative: np.ndarray
) -> dict[str, Any]:
    """Compare two arrays using the bit-for-bit Lane A requirement."""
    reference_digest = array_digest(reference)
    alternative_digest = array_digest(alternative)
    same_shape = reference.shape == alternative.shape
    same_dtype = reference.dtype == alternative.dtype
    same_bytes = same_shape and same_dtype and reference_digest == alternative_digest
    return {
        "name": name,
        "reference_shape": list(reference.shape),
        "alternative_shape": list(alternative.shape),
        "reference_dtype": str(reference.dtype),
        "alternative_dtype": str(alternative.dtype),
        "reference_sha256": reference_digest,
        "alternative_sha256": alternative_digest,
        "same_shape": same_shape,
        "same_dtype": same_dtype,
        "same_bytes": same_bytes,
        "max_abs_difference": max_abs_difference(reference, alternative),
    }


def signed_metric_delta(reference: float, alternative: float) -> dict[str, float]:
    """Return alternative minus reference and its absolute magnitude."""
    signed = float(alternative - reference)
    return {"signed": signed, "absolute": abs(signed)}


def accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Compute accuracy after validating one-dimensional aligned arrays."""
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    if labels.shape != predictions.shape:
        raise ValueError(
            f"Label/prediction shape mismatch: {labels.shape} != {predictions.shape}"
        )
    return float(np.mean(labels == predictions))


def verify_pairs(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Verify a named collection of paired arrays."""
    comparisons = [
        compare_arrays(name, reference, alternative)
        for name, (reference, alternative) in pairs.items()
    ]
    return {
        "lane": "A_coordinate_only",
        "passed": all(item["same_bytes"] for item in comparisons),
        "comparisons": comparisons,
    }


def _load(path: str | Path) -> np.ndarray:
    return np.load(Path(path), allow_pickle=False)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify bit-for-bit identity for the coordinate-only lane."
    )
    parser.add_argument("--reference-x", required=True)
    parser.add_argument("--alternative-x", required=True)
    parser.add_argument("--reference-y", required=True)
    parser.add_argument("--alternative-y", required=True)
    parser.add_argument("--reference-predictions")
    parser.add_argument("--alternative-predictions")
    parser.add_argument("--reference-probabilities")
    parser.add_argument("--alternative-probabilities")
    parser.add_argument("--json-output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "features": (_load(args.reference_x), _load(args.alternative_x)),
        "labels": (_load(args.reference_y), _load(args.alternative_y)),
    }

    optional_pairs = (
        (
            "predictions",
            args.reference_predictions,
            args.alternative_predictions,
        ),
        (
            "probabilities",
            args.reference_probabilities,
            args.alternative_probabilities,
        ),
    )
    for name, reference_path, alternative_path in optional_pairs:
        if bool(reference_path) != bool(alternative_path):
            raise ValueError(f"Both {name} paths must be supplied together.")
        if reference_path:
            pairs[name] = (_load(reference_path), _load(alternative_path))

    report = verify_pairs(pairs)
    if "predictions" in pairs:
        labels = pairs["labels"][0]
        reference_accuracy = accuracy(labels, pairs["predictions"][0])
        alternative_accuracy = accuracy(labels, pairs["predictions"][1])
        report["accuracy"] = {
            "reference": reference_accuracy,
            "alternative": alternative_accuracy,
            "delta": signed_metric_delta(reference_accuracy, alternative_accuracy),
        }

    payload = json.dumps(report, indent=2, sort_keys=True)
    print(payload)
    if args.json_output:
        Path(args.json_output).write_text(payload + "\n", encoding="utf-8")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
