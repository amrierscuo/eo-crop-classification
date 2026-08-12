"""Validate the forward-only Direction 1 full-stage v2 artifact contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_full_stage_v2.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "notebook_outputs" / "01_direction" / "full_stage" / "INPUT_AUDIT.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    contracts = [config["base_protocol"], *config["artifact_contracts"]]
    checks = []
    errors = []
    for contract in contracts:
        path = PROJECT_ROOT / contract["path"]
        actual = sha256_file(path) if path.is_file() else None
        passed = actual == contract["sha256"]
        checks.append(
            {
                "path": contract["path"],
                "exists": path.is_file(),
                "expected_sha256": contract["sha256"],
                "actual_sha256": actual,
                "passed": passed,
            }
        )
        if not passed:
            errors.append(f"artifact contract failed: {contract['path']}")
    factor_counts = {key: len(value) for key, value in config["factors"].items()}
    if factor_counts != {"geometry": 4, "grid": 3, "view": 4}:
        errors.append(f"unexpected factor counts: {factor_counts}")
    result = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "config": args.config.relative_to(PROJECT_ROOT).as_posix(),
        "config_sha256": sha256_file(args.config),
        "factor_counts": factor_counts,
        "artifact_checks": checks,
        "errors": errors,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
