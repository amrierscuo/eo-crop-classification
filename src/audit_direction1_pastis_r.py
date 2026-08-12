"""Audit the complete extracted PASTIS-R release before Direction 1 training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis_r"
DEFAULT_DOWNLOAD_STATUS = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_download"
    / "PASTIS_R_DOWNLOAD_STATUS.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_download"
    / "PASTIS_R_DATA_AUDIT.json"
)
EXPECTED_MD5 = "4887513d6c2d2b07fa935d325bd53e09"
ARRAY_LAYOUT = {
    "s2": ("DATA_S2", "S2_"),
    "s1a": ("DATA_S1A", "S1A_"),
    "s1d": ("DATA_S1D", "S1D_"),
    "semantic": ("ANNOTATIONS", "TARGET_"),
    "instance": ("INSTANCE_ANNOTATIONS", "INSTANCES_"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--download-status", type=Path, default=DEFAULT_DOWNLOAD_STATUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - official published checksum
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def expected_paths(root: Path, patch_id: int) -> dict[str, Path]:
    return {
        "s2": root / "DATA_S2" / f"S2_{patch_id}.npy",
        "s1a": root / "DATA_S1A" / f"S1A_{patch_id}.npy",
        "s1d": root / "DATA_S1D" / f"S1D_{patch_id}.npy",
        "semantic": root / "ANNOTATIONS" / f"TARGET_{patch_id}.npy",
        "instance": root / "INSTANCE_ANNOTATIONS" / f"INSTANCES_{patch_id}.npy",
    }


def discover_array_ids(root: Path) -> dict[str, set[int]]:
    """Return IDs encoded by the canonical filenames in each release directory."""
    discovered: dict[str, set[int]] = {}
    for kind, (directory, prefix) in ARRAY_LAYOUT.items():
        identifiers: set[int] = set()
        for path in (root / directory).glob(f"{prefix}*.npy"):
            suffix = path.stem.removeprefix(prefix)
            if suffix.isdigit():
                identifiers.add(int(suffix))
        discovered[kind] = identifiers
    return discovered


def validate_array(kind: str, array: np.ndarray, temporal_count: int | None) -> list[str]:
    errors: list[str] = []
    shape = tuple(int(value) for value in array.shape)
    if kind == "s2":
        if len(shape) != 4 or shape[1:] != (10, 128, 128) or shape[0] <= 0:
            errors.append(f"invalid shape {shape}, expected T x 10 x 128 x 128")
        if array.dtype != np.dtype("int16"):
            errors.append(f"invalid dtype {array.dtype}, expected int16")
    elif kind in {"s1a", "s1d"}:
        if len(shape) != 4 or shape[1:] != (3, 128, 128) or shape[0] <= 0:
            errors.append(f"invalid shape {shape}, expected T x 3 x 128 x 128")
        if not np.issubdtype(array.dtype, np.floating):
            errors.append(f"invalid dtype {array.dtype}, expected floating point")
    elif kind == "semantic":
        if shape != (3, 128, 128):
            errors.append(f"invalid shape {shape}, expected 3 x 128 x 128")
        if not np.issubdtype(array.dtype, np.integer):
            errors.append(f"invalid dtype {array.dtype}, expected integer")
    elif kind == "instance":
        if shape != (128, 128):
            errors.append(f"invalid shape {shape}, expected 128 x 128")
        if not np.issubdtype(array.dtype, np.integer):
            errors.append(f"invalid dtype {array.dtype}, expected integer")
    if temporal_count is not None and len(shape) == 4 and shape[0] != temporal_count:
        errors.append(f"temporal length {shape[0]} != metadata length {temporal_count}")
    return errors


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    download = load_json(args.download_status)
    released = args.root / "PASTIS-R"
    metadata_path = released / "metadata.geojson"
    archive_path = args.root / "PASTIS-R.zip"
    errors: list[str] = []
    warnings: list[str] = []

    if download.get("phase") != "complete" or download.get("status") != "verified":
        errors.append(
            f"download/extraction status is not complete+verified: "
            f"{download.get('phase')} / {download.get('status')}"
        )
    recorded_md5 = download.get("actual_md5")
    if recorded_md5 != EXPECTED_MD5:
        if archive_path.is_file():
            recorded_md5 = md5_file(archive_path)
            warnings.append(
                "extraction status omitted the prior archive hash; MD5 was independently recomputed"
            )
        if recorded_md5 != EXPECTED_MD5:
            errors.append("official archive MD5 is absent or incorrect")
    if not metadata_path.is_file():
        errors.append(f"metadata is missing: {metadata_path}")
        audit = {
            "audit_version": 1,
            "status": "invalid",
            "created_utc": datetime.now(UTC).isoformat(),
            "errors": errors,
            "warnings": warnings,
        }
        write_json(args.output, audit)
        print(json.dumps(audit, indent=2))
        return 1

    metadata = load_json(metadata_path)
    features = metadata.get("features", [])
    records: dict[int, dict[str, Any]] = {}
    for feature in features:
        properties = feature.get("properties", {})
        patch_id = int(properties["ID_PATCH"])
        if patch_id in records:
            errors.append(f"duplicate metadata patch ID {patch_id}")
        records[patch_id] = properties

    expected_scale = config["datasets"]["primary"]["expected_scale"]
    expected_patch_count = int(expected_scale["patches"])
    if len(records) != expected_patch_count:
        errors.append(f"metadata patch count {len(records)} != {expected_patch_count}")
    fold_counts = Counter(int(properties["Fold"]) for properties in records.values())
    if set(fold_counts) != {1, 2, 3, 4, 5}:
        errors.append(f"unexpected official folds: {sorted(fold_counts)}")

    metadata_ids = set(records)
    directory_ids = discover_array_ids(released)
    extra_ids = {
        kind: sorted(identifiers - metadata_ids)
        for kind, identifiers in directory_ids.items()
    }
    missing_ids = {
        kind: sorted(metadata_ids - identifiers)
        for kind, identifiers in directory_ids.items()
    }
    missing: dict[str, list[int]] = {kind: [] for kind in ARRAY_LAYOUT}
    invalid_arrays: list[dict[str, Any]] = []
    total_bytes = Counter()
    orphan_total_bytes = Counter()
    temporal_lengths: dict[str, list[int]] = {"s2": [], "s1a": [], "s1d": []}
    semantic_labels: set[int] = set()
    parcel_count = 0

    for position, patch_id in enumerate(sorted(records), start=1):
        properties = records[patch_id]
        date_counts = {
            "s2": len(properties.get("dates-S2", {})),
            "s1a": len(properties.get("dates-S1A", {})),
            "s1d": len(properties.get("dates-S1D", {})),
        }
        arrays: dict[str, np.ndarray] = {}
        for kind, path in expected_paths(released, patch_id).items():
            if not path.is_file():
                missing[kind].append(patch_id)
                continue
            total_bytes[kind] += path.stat().st_size
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
            except Exception as error:  # corrupt header or truncated file
                invalid_arrays.append(
                    {"patch_id": patch_id, "kind": kind, "error": f"{type(error).__name__}: {error}"}
                )
                continue
            arrays[kind] = array
            array_errors = validate_array(kind, array, date_counts.get(kind))
            if array_errors:
                invalid_arrays.append(
                    {"patch_id": patch_id, "kind": kind, "errors": array_errors}
                )
            if kind in temporal_lengths and array.ndim == 4:
                temporal_lengths[kind].append(int(array.shape[0]))
        if "semantic" in arrays:
            values = np.unique(np.asarray(arrays["semantic"][0]))
            semantic_labels.update(int(value) for value in values)
        if "instance" in arrays:
            values = np.unique(np.asarray(arrays["instance"]))
            parcel_count += int((values > 0).sum())
        if position % 250 == 0 or position == len(records):
            print(f"audit {position:04d}/{len(records):04d}", flush=True)

    for kind, identifiers in missing.items():
        if identifiers:
            errors.append(f"{kind}: {len(identifiers)} missing arrays")

    # PASTIS-R's official loader is metadata-driven.  The published archive contains
    # 35 additional temporal-only IDs in all three sensor directories, without
    # metadata or annotations.  Preserve and audit those files, but exclude them
    # from the usable dataset contract.  Any asymmetric or labelled extra remains
    # a hard error because it would indicate a different release anomaly.
    temporal_kinds = ("s2", "s1a", "s1d")
    temporal_extra_sets = {kind: set(extra_ids[kind]) for kind in temporal_kinds}
    common_temporal_extras = temporal_extra_sets["s2"]
    temporal_extras_symmetric = all(
        identifiers == common_temporal_extras
        for identifiers in temporal_extra_sets.values()
    )
    labelled_extras = set(extra_ids["semantic"]) | set(extra_ids["instance"])
    if any(missing_ids.values()):
        # This duplicates the per-record file check intentionally: it proves that
        # filename-set reconciliation and file loading reached the same result.
        errors.append(
            "directory ID reconciliation found missing metadata-referenced arrays: "
            + ", ".join(
                f"{kind}={len(identifiers)}"
                for kind, identifiers in missing_ids.items()
                if identifiers
            )
        )
    if labelled_extras:
        errors.append(
            f"annotation directories contain {len(labelled_extras)} IDs absent from metadata"
        )
    if not temporal_extras_symmetric:
        errors.append(
            "temporal IDs absent from metadata differ across S2, S1A, and S1D"
        )
    elif common_temporal_extras:
        warnings.append(
            f"excluded {len(common_temporal_extras)} upstream temporal-only orphan IDs "
            "present symmetrically in S2/S1A/S1D and absent from metadata/annotations"
        )

    orphan_invalid_arrays: list[dict[str, Any]] = []
    if temporal_extras_symmetric:
        for kind in temporal_kinds:
            directory, prefix = ARRAY_LAYOUT[kind]
            for patch_id in sorted(common_temporal_extras):
                path = released / directory / f"{prefix}{patch_id}.npy"
                orphan_total_bytes[kind] += path.stat().st_size
                try:
                    array = np.load(path, mmap_mode="r", allow_pickle=False)
                except Exception as error:  # corrupt header or truncated file
                    orphan_invalid_arrays.append(
                        {
                            "patch_id": patch_id,
                            "kind": kind,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    continue
                array_errors = validate_array(kind, array, None)
                if array_errors:
                    orphan_invalid_arrays.append(
                        {"patch_id": patch_id, "kind": kind, "errors": array_errors}
                    )
    if orphan_invalid_arrays:
        errors.append(
            f"{len(orphan_invalid_arrays)} temporal-only orphan arrays have invalid headers, "
            "shapes, or dtypes"
        )
    if invalid_arrays:
        errors.append(f"{len(invalid_arrays)} arrays have invalid headers, shapes, dtypes, or dates")
    expected_crop_classes = int(expected_scale["crop_classes"])
    observed_crop_labels = sorted(value for value in semantic_labels if 1 <= value <= 18)
    if len(observed_crop_labels) != expected_crop_classes:
        errors.append(
            f"observed {len(observed_crop_labels)} crop labels != {expected_crop_classes}: "
            f"{observed_crop_labels}"
        )
    expected_parcels = int(expected_scale["parcels"])
    if parcel_count != expected_parcels:
        warnings.append(
            f"unique positive instance IDs sum to {parcel_count}, while the published scale "
            f"declares {expected_parcels}; retain both values in provenance"
        )

    file_counts = {kind: len(identifiers) for kind, identifiers in directory_ids.items()}

    audit = {
        "audit_version": 2,
        "status": "verified" if not errors else "invalid",
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset": "PASTIS-R",
        "official_record": "https://zenodo.org/records/5735646",
        "doi": "10.5281/zenodo.5735646",
        "archive": {
            "path": str(archive_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "bytes": archive_path.stat().st_size if archive_path.is_file() else 0,
            "expected_md5": EXPECTED_MD5,
            "actual_md5": recorded_md5,
        },
        "metadata": {
            "path": str(metadata_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(metadata_path),
            "patches": len(records),
            "fold_counts": {str(key): int(value) for key, value in sorted(fold_counts.items())},
        },
        "arrays": {
            "file_counts": file_counts,
            "metadata_referenced_counts": {
                kind: len(identifiers & metadata_ids)
                for kind, identifiers in directory_ids.items()
            },
            "total_bytes": {key: int(value) for key, value in total_bytes.items()},
            "total_gib": round(sum(total_bytes.values()) / (1024**3), 3),
            "missing_counts": {key: len(value) for key, value in missing.items()},
            "invalid_count": len(invalid_arrays),
            "invalid_examples": invalid_arrays[:25],
            "temporal_length_ranges": {
                key: [min(values), max(values)] if values else None
                for key, values in temporal_lengths.items()
            },
            "temporal_only_orphans": {
                "policy": "preserved_and_excluded_by_metadata_join",
                "symmetric_across_sensors": temporal_extras_symmetric,
                "ids_by_kind": extra_ids,
                "count": len(common_temporal_extras) if temporal_extras_symmetric else None,
                "total_bytes": {
                    key: int(value) for key, value in orphan_total_bytes.items()
                },
                "invalid_count": len(orphan_invalid_arrays),
                "invalid_examples": orphan_invalid_arrays[:25],
            },
        },
        "annotations": {
            "semantic_labels": sorted(semantic_labels),
            "crop_labels": observed_crop_labels,
            "summed_unique_positive_instance_ids": parcel_count,
            "published_parcels": expected_parcels,
        },
        "config_sha256": sha256_file(args.config),
        "download_status_sha256": sha256_file(args.download_status),
        "warnings": warnings,
        "errors": errors,
    }
    write_json(args.output, audit)
    print(json.dumps({"status": audit["status"], "output": str(args.output), "errors": errors, "warnings": warnings}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
