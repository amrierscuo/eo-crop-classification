"""Validate the frozen inputs and setup contract for research direction 1.

The validator deliberately uses only the Python standard library. It can run
before the large PASTIS-R data are downloaded and produces a deterministic
audit record suitable for version control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "INPUT_AUDIT.json"
DEFAULT_GATE_DECISION = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "viability_gate" / "full" / "GATE_DECISION.json"
DEFAULT_FALLBACK_DECISION = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "empirical_fallback"
    / "full"
    / "FALLBACK_DECISION.json"
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_project_path(relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"Public contracts must use project-relative paths: {relative_path}")
    resolved = (PROJECT_ROOT / path).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Path escapes the project root: {relative_path}") from exc
    return resolved


def audit_hashed_file(relative_path: str, expected_sha256: str, required: bool = True) -> dict[str, Any]:
    path = resolve_project_path(relative_path)
    record: dict[str, Any] = {
        "path": Path(relative_path).as_posix(),
        "required": required,
        "exists": path.is_file(),
        "expected_sha256": expected_sha256.lower(),
    }
    if not path.is_file():
        record["status"] = "missing"
        return record
    actual = sha256_file(path)
    record.update({"bytes": path.stat().st_size, "actual_sha256": actual, "status": "verified" if actual == expected_sha256.lower() else "hash_mismatch"})
    return record


def audit_existing_file(relative_path: str) -> dict[str, Any]:
    path = resolve_project_path(relative_path)
    return {
        "path": Path(relative_path).as_posix(),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
    }


def expected_ids(items: Iterable[dict[str, Any]]) -> list[str]:
    return [str(item["id"]) for item in items]


def dataset_available(dataset: dict[str, Any], path: Path) -> bool:
    """Require the released PASTIS directory contract, not a partial archive."""
    if str(dataset["id"]) in {"PASTIS-R", "PASTIS100"}:
        extracted = path / "PASTIS-R"
        required = (
            extracted / "metadata.geojson",
            extracted / "DATA_S2",
            extracted / "DATA_S1A",
            extracted / "DATA_S1D",
            extracted / "ANNOTATIONS",
            extracted / "INSTANCE_ANNOTATIONS",
        )
        return required[0].is_file() and all(item.is_dir() for item in required[1:])
    return path.is_dir() and any(path.iterdir())


def build_audit(config_path: Path = DEFAULT_CONFIG, verify_checkpoints: bool = True) -> dict[str, Any]:
    config = load_json(config_path)
    upstream = config["upstream_contracts"]
    prediction_contract = load_json(resolve_project_path(upstream["direction2_predictions"]))
    model_contract = load_json(resolve_project_path(upstream["direction2_models"]))
    direction3_record = load_json(resolve_project_path(upstream["direction3_reproducibility"]))

    errors: list[str] = []
    warnings: list[str] = []

    expected_geometry = expected_ids(config["frozen_protocol"]["geometry_conditions"])[1:]
    prediction_ids = expected_ids(prediction_contract["conditions"])
    if prediction_ids != expected_geometry:
        errors.append(f"Direction 2 prediction conditions differ: {prediction_ids} != {expected_geometry}")

    expected_model_ids = [
        "official_ftw_ccby_zero_shot",
        "rwanda_boundary_single_date",
        "rwanda_boundary_two_date",
    ]
    model_ids = expected_ids(model_contract["models"])
    if model_ids != expected_model_ids:
        errors.append(f"Direction 2 model IDs differ: {model_ids} != {expected_model_ids}")

    checkpoint_records: list[dict[str, Any]] = []
    for model in model_contract["models"]:
        if verify_checkpoints:
            record = audit_hashed_file(model["checkpoint"], model["checkpoint_sha256"])
        else:
            record = audit_existing_file(model["checkpoint"])
            record["expected_sha256"] = model["checkpoint_sha256"]
            record["status"] = "present_not_hashed" if record["exists"] else "missing"
        record["model_id"] = model["id"]
        checkpoint_records.append(record)
        if verify_checkpoints and record["status"] != "verified":
            errors.append(f"Checkpoint {model['id']} is not verified: {record['status']}")

    direction3_files: list[dict[str, Any]] = []
    if direction3_record.get("status") != "completed":
        errors.append("Direction 3 reproducibility record is not completed")
    required_direction3 = {
        upstream["direction3_metrics"],
        upstream["direction3_deltas"],
        upstream["direction3_feature_effects"],
    }
    direction3_by_path = {
        Path(item["path"]).as_posix(): item for item in direction3_record.get("files", [])
    }
    for relative_path in sorted(required_direction3):
        source = direction3_by_path.get(Path(relative_path).as_posix())
        if source is None:
            errors.append(f"Direction 3 record does not list {relative_path}")
            direction3_files.append(audit_existing_file(relative_path))
            continue
        record = audit_hashed_file(relative_path, source["sha256"])
        direction3_files.append(record)
        if record["status"] != "verified":
            errors.append(f"Direction 3 artifact is not verified: {relative_path}")

    data_state: dict[str, dict[str, Any]] = {}
    for role in ("primary", "smoke", "auxiliary"):
        dataset = config["datasets"][role]
        path = resolve_project_path(dataset["local_root"])
        data_state[role] = {
            "id": dataset["id"],
            "local_root": Path(dataset["local_root"]).as_posix(),
            "available": dataset_available(dataset, path),
        }
    if not data_state["smoke"]["available"]:
        warnings.append("PASTIS100 is not downloaded; setup validation can still pass")
    if not data_state["primary"]["available"]:
        warnings.append("PASTIS-R is not downloaded; the full Direction 1 run is intentionally pending")

    gate_decision = load_json(DEFAULT_GATE_DECISION) if DEFAULT_GATE_DECISION.is_file() else None
    if gate_decision is not None and gate_decision.get("profile") != "full":
        errors.append("Canonical geometry gate decision is not a full-profile result")
    fallback_decision = (
        load_json(DEFAULT_FALLBACK_DECISION) if DEFAULT_FALLBACK_DECISION.is_file() else None
    )
    if fallback_decision is not None:
        if fallback_decision.get("profile") != "full":
            errors.append("Canonical empirical fallback decision is not a full-profile result")
        if fallback_decision.get("passed") is not True:
            errors.append("Canonical empirical fallback is present but not authorized")

    overlap = config["provenance_findings"]
    if overlap["point_tile_overlaps"] != 0:
        errors.append("The frozen CropHarvest-FTW Rwanda overlap finding must remain zero")

    audit = {
        "audit_version": 1,
        "study_id": config["study_id"],
        "status": "invalid",
        "config": str(config_path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/"),
        "repository": config["repository"],
        "protocol_summary": {
            "geometry_conditions": expected_ids(config["frozen_protocol"]["geometry_conditions"]),
            "grid_conditions": expected_ids(config["frozen_protocol"]["grid_conditions"]),
            "primary_spatial_blocks_metres": config["frozen_protocol"]["spatial_blocks"]["primary_metres"],
            "secondary_spatial_blocks_metres": config["frozen_protocol"]["spatial_blocks"]["secondary_sensitivity_metres"],
            "view_conditions": expected_ids(config["frozen_protocol"]["view_conditions"]),
            "authorized_empirical_geometry_conditions": [
                item["id"]
                for item in config["viability_gate"]["fallback_protocol"][
                    "authorized_output_conditions"
                ]
            ],
        },
        "upstream": {
            "direction2_prediction_contract": audit_existing_file(upstream["direction2_predictions"]),
            "direction2_model_contract": audit_existing_file(upstream["direction2_models"]),
            "direction2_checkpoints": checkpoint_records,
            "direction3_status": direction3_record.get("status"),
            "direction3_artifacts": direction3_files,
        },
        "datasets": data_state,
        "geometry_gate": gate_decision,
        "empirical_fallback": fallback_decision,
        "cross_dataset_overlap": {
            "crop_harvest_rwanda_unique_points": overlap["crop_harvest_rwanda_unique_points"],
            "ftw_rwanda_tiles": overlap["ftw_rwanda_tiles"],
            "point_tile_overlaps": overlap["point_tile_overlaps"],
            "consequence": "CropHarvest Rwanda is auxiliary and cannot be a direct pixel-level bridge to FTW Rwanda.",
        },
        "local_context_policy": overlap["policy"],
        "warnings": warnings,
        "errors": errors,
    }
    if not errors:
        if fallback_decision is not None:
            audit["status"] = str(fallback_decision["status"])
        elif gate_decision is not None:
            audit["status"] = str(gate_decision["status"])
        elif data_state["smoke"]["available"]:
            audit["status"] = "ready_for_viability_gate"
        else:
            audit["status"] = "ready_for_smoke_download"
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-checkpoint-hashes", action="store_true")
    parser.add_argument("--require-smoke-data", action="store_true")
    parser.add_argument("--require-full-data", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = build_audit(args.config.resolve(), verify_checkpoints=not args.skip_checkpoint_hashes)
    if args.require_smoke_data and not audit["datasets"]["smoke"]["available"]:
        audit["errors"].append("PASTIS100 is required but unavailable")
    if args.require_full_data and not audit["datasets"]["primary"]["available"]:
        audit["errors"].append("PASTIS-R is required but unavailable")
    if audit["errors"]:
        audit["status"] = "invalid"

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "errors": len(audit["errors"]), "warnings": len(audit["warnings"]), "output": str(output)}, indent=2))
    return 0 if not audit["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
