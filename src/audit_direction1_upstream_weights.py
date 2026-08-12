"""Verify the official U-TAE and U-TAE+PAPs archives and checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models" / "direction1" / "upstream" / "utae-paps"
OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "UPSTREAM_WEIGHTS_AUDIT.json"

ASSETS = (
    {
        "id": "utae_paps_panoptic",
        "source_url": "https://zenodo.org/records/5172301/files/UTAE%2BPAPs_PanopticSeg_weights.zip?download=1",
        "archive": "UTAE+PAPs_PanopticSeg_weights.zip",
        "directory": "UTAE_PAPs",
        "bytes": 61_999_770,
        "md5": "7a2910a2a48e1f016b7158a433b25ca1",
        "sha256": "92ae7cb7b25c586d89e627d049e2b39ad4db9a63606343ec65e6c8ef4d987a90",
        "expected_state_tensors": 231,
    },
    {
        "id": "utae_semantic",
        "source_url": "https://zenodo.org/records/5172293/files/UTAE_SemanticSeg_weights.zip?download=1",
        "archive": "UTAE_SemanticSeg_weights.zip",
        "directory": "UATE_zenodo",
        "bytes": 57_766_390,
        "md5": "91bf47d219927b2a686ec662132f754f",
        "sha256": "43a9db40ca002d9feac3a6b387838f24c3a7191b4257065d83206379f8ef957a",
        "expected_state_tensors": 158,
    },
)


def digest(path: Path, algorithm: str) -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def main() -> int:
    errors: list[str] = []
    records: list[dict[str, object]] = []

    for specification in ASSETS:
        archive = MODEL_ROOT / str(specification["archive"])
        directory = MODEL_ROOT / str(specification["directory"])
        record: dict[str, object] = {
            "id": specification["id"],
            "source_url": specification["source_url"],
            "archive": relative(archive),
            "directory": relative(directory),
        }
        if not archive.is_file():
            errors.append(f"Missing archive: {relative(archive)}")
            record["status"] = "missing"
            records.append(record)
            continue

        actual_bytes = archive.stat().st_size
        actual_md5 = digest(archive, "md5")
        actual_sha256 = digest(archive, "sha256")
        archive_verified = (
            actual_bytes == specification["bytes"]
            and actual_md5 == specification["md5"]
            and actual_sha256 == specification["sha256"]
        )
        record["archive_verification"] = {
            "bytes": actual_bytes,
            "expected_bytes": specification["bytes"],
            "md5": actual_md5,
            "expected_md5": specification["md5"],
            "sha256": actual_sha256,
            "expected_sha256": specification["sha256"],
            "verified": archive_verified,
        }
        if not archive_verified:
            errors.append(f"Archive verification failed: {relative(archive)}")

        folds: list[dict[str, object]] = []
        for fold in range(1, 6):
            checkpoint = directory / f"Fold_{fold}" / "model.pth.tar"
            fold_record: dict[str, object] = {"fold": fold, "checkpoint": relative(checkpoint)}
            if not checkpoint.is_file():
                fold_record["status"] = "missing"
                errors.append(f"Missing checkpoint: {relative(checkpoint)}")
            else:
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state = payload.get("state_dict") if isinstance(payload, dict) else None
                tensor_count = len(state) if isinstance(state, dict) else None
                fold_record.update(
                    {
                        "status": "loadable" if tensor_count == specification["expected_state_tensors"] else "unexpected_state",
                        "bytes": checkpoint.stat().st_size,
                        "epoch": payload.get("epoch") if isinstance(payload, dict) else None,
                        "state_tensor_count": tensor_count,
                    }
                )
                if fold_record["status"] != "loadable":
                    errors.append(f"Unexpected state dictionary: {relative(checkpoint)}")
            folds.append(fold_record)

        record["folds"] = folds
        record["status"] = "verified" if archive_verified and all(item["status"] == "loadable" for item in folds) else "invalid"
        records.append(record)

    audit = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "torch": torch.__version__,
        "assets": records,
        "errors": errors,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "output": str(OUTPUT), "errors": errors}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
