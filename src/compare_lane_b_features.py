"""Compare paired Lane B feature tensors without assuming an effect direction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(reference: np.ndarray, alternative: np.ndarray) -> dict:
    if reference.shape != alternative.shape:
        raise ValueError(f"Feature shape mismatch: {reference.shape} != {alternative.shape}")
    if reference.ndim != 3:
        raise ValueError("Expected feature tensors with shape N x T x B.")
    difference = alternative.astype(np.float64) - reference.astype(np.float64)
    finite = np.isfinite(reference) & np.isfinite(alternative)
    if not finite.any():
        raise ValueError("No paired finite feature values.")

    overall_values = difference[finite]
    per_band = []
    for band in range(reference.shape[2]):
        band_values = difference[:, :, band][finite[:, :, band]]
        per_band.append(
            {
                "band_index": band,
                "paired_values": int(band_values.size),
                "mean_signed_difference": float(np.mean(band_values)),
                "mean_absolute_difference": float(np.mean(np.abs(band_values))),
                "root_mean_square_difference": float(
                    np.sqrt(np.mean(np.square(band_values)))
                ),
                "max_absolute_difference": float(np.max(np.abs(band_values))),
            }
        )
    return {
        "shape": list(reference.shape),
        "paired_values": int(overall_values.size),
        "mean_signed_difference": float(np.mean(overall_values)),
        "mean_absolute_difference": float(np.mean(np.abs(overall_values))),
        "root_mean_square_difference": float(
            np.sqrt(np.mean(np.square(overall_values)))
        ),
        "max_absolute_difference": float(np.max(np.abs(overall_values))),
        "per_band": per_band,
    }


def _load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return archive["ids"], archive["features"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two paired N x T x B feature archives from Lane B."
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--alternative", required=True)
    parser.add_argument("--json-output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    reference_ids, reference = _load(args.reference)
    alternative_ids, alternative = _load(args.alternative)
    if not np.array_equal(reference_ids, alternative_ids):
        raise ValueError("Parcel identifiers or their order differ between conditions.")
    report = summarize(reference, alternative)
    report["reference"] = str(Path(args.reference).resolve())
    report["alternative"] = str(Path(args.alternative).resolve())
    report["effect_definition"] = "alternative minus reference"
    payload = json.dumps(report, indent=2, sort_keys=True)
    print(payload)
    if args.json_output:
        Path(args.json_output).write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
