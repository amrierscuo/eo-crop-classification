"""Audit the clean and executed Direction 1 notebook pair."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import nbformat

from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_ROOT = PROJECT_ROOT / "notebooks"
OUTPUT_ROOT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "notebook_final"


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def main() -> int:
    source_path = NOTEBOOK_ROOT / "01_Integrated_Crop_Classification_UNRUN.ipynb"
    executed_path = NOTEBOOK_ROOT / "01_Integrated_Crop_Classification_RUNNED.ipynb"
    source = nbformat.read(source_path, as_version=4)
    executed = nbformat.read(executed_path, as_version=4)
    source_code = [cell for cell in source.cells if cell.cell_type == "code"]
    executed_code = [cell for cell in executed.cells if cell.cell_type == "code"]
    errors = [
        {"cell_id": cell.id, "ename": output.get("ename"), "evalue": output.get("evalue")}
        for cell in executed_code
        for output in cell.outputs
        if output.output_type == "error"
    ]
    image_outputs = sum(
        "image/png" in output.get("data", {})
        for cell in executed_code
        for output in cell.outputs
        if output.output_type in {"display_data", "execute_result"}
    )
    source_clean = all(cell.execution_count is None and not cell.outputs for cell in source_code)
    expected_counts = list(range(1, len(executed_code) + 1))
    actual_counts = [cell.execution_count for cell in executed_code]
    sources_identical = [cell.source for cell in source.cells] == [
        cell.source for cell in executed.cells
    ]
    ids_identical = [cell.id for cell in source.cells] == [cell.id for cell in executed.cells]
    status = "verified" if all(
        [
            len(source.cells) == len(executed.cells) == 26,
            len(source_code) == len(executed_code) == 13,
            source_clean,
            actual_counts == expected_counts,
            not errors,
            image_outputs == 4,
            sources_identical,
            ids_identical,
        ]
    ) else "failed"
    audit = {
        "audit_version": 1,
        "status": status,
        "source_notebook": portable(source_path),
        "executed_notebook": portable(executed_path),
        "cells": len(source.cells),
        "code_cells": len(source_code),
        "source_clean": source_clean,
        "execution_counts": actual_counts,
        "execution_counts_sequential": actual_counts == expected_counts,
        "error_outputs": errors,
        "embedded_png_outputs": image_outputs,
        "cell_sources_identical": sources_identical,
        "cell_ids_identical": ids_identical,
        "source_sha256": sha256_file(source_path),
        "executed_sha256": sha256_file(executed_path),
    }
    if status != "verified":
        raise RuntimeError(json.dumps(audit, indent=2))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT_ROOT / "NOTEBOOK_AUDIT.json"
    write_json(audit_path, audit)
    runner = Path(__file__)
    write_json(
        OUTPUT_ROOT / "RUN_MANIFEST.json",
        {
            "manifest_version": 1,
            "status": "completed",
            "python": sys.version,
            "platform": platform.platform(),
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in [source_path, executed_path, runner]
            ],
            "artifacts": [
                {
                    "path": portable(audit_path),
                    "bytes": audit_path.stat().st_size,
                    "sha256": sha256_file(audit_path),
                }
            ],
        },
    )
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
