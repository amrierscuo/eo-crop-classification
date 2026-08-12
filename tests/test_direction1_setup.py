from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path, PureWindowsPath
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from validate_direction1_setup import build_audit, dataset_available  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "direction1_integrated_pastisr.json"
MODEL_CONTRACT_PATH = PROJECT_ROOT / "notebook_outputs" / "02_direction" / "full" / "DIRECTION1_MODEL_CONTRACT.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def is_absolute_filesystem_path(value: str) -> bool:
    if re.match(r"^[a-z][a-z0-9+.-]*://", value, flags=re.IGNORECASE):
        return False
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


class Direction1ProtocolTests(unittest.TestCase):
    def test_partial_pastis_archive_is_not_available(self):
        dataset = {"id": "PASTIS-R"}
        root = PROJECT_ROOT / "data" / "direction1" / "pastis_r"
        self.assertEqual(
            dataset_available(dataset, root),
            (root / "PASTIS-R" / "metadata.geojson").is_file(),
        )

    @classmethod
    def setUpClass(cls):
        cls.config = load_json(CONFIG_PATH)
        cls.models = load_json(MODEL_CONTRACT_PATH)

    def test_primary_and_smoke_datasets_are_frozen(self):
        self.assertEqual(self.config["datasets"]["primary"]["id"], "PASTIS-R")
        self.assertEqual(self.config["datasets"]["smoke"]["id"], "PASTIS100")
        self.assertFalse(self.config["datasets"]["auxiliary"]["enabled_in_primary_notebook"])

    def test_factorial_conditions_and_scales(self):
        protocol = self.config["frozen_protocol"]
        self.assertEqual(
            [item["id"] for item in protocol["geometry_conditions"]],
            [
                "oracle_reference_instances",
                "official_ftw_ccby_zero_shot",
                "fused_teacher_plus_rwanda_boundary_single_date",
                "fused_teacher_plus_rwanda_boundary_two_date",
            ],
        )
        self.assertEqual(
            [item["id"] for item in protocol["grid_conditions"]],
            ["native_reference", "lambert93_roundtrip_nearest", "lambert93_roundtrip_bilinear"],
        )
        self.assertEqual(protocol["spatial_blocks"]["primary_metres"], [1000, 5000])
        self.assertEqual(protocol["spatial_blocks"]["secondary_sensitivity_metres"], [2000])
        self.assertEqual(len(protocol["view_conditions"]), 4)

    def test_direction2_model_contract_is_complete(self):
        self.assertEqual(
            [model["id"] for model in self.models["models"]],
            ["official_ftw_ccby_zero_shot", "rwanda_boundary_single_date", "rwanda_boundary_two_date"],
        )
        for model in self.models["models"]:
            self.assertRegex(model["checkpoint_sha256"], r"^[0-9a-f]{64}$")
            self.assertFalse(is_absolute_filesystem_path(model["checkpoint"]))
        self.assertEqual(self.models["input_policy"]["reflectance_divisor"], 3000.0)

    def test_public_setup_contains_no_absolute_local_paths(self):
        for document in (self.config, self.models):
            absolute = [value for value in strings(document) if is_absolute_filesystem_path(value)]
            self.assertEqual(absolute, [])

    def test_rwanda_overlap_finding_prevents_false_join(self):
        finding = self.config["provenance_findings"]
        self.assertEqual(finding["point_tile_overlaps"], 0)
        self.assertFalse(finding["telegram_export_materials_publishable"])

    def test_publication_and_inference_outputs_are_declared(self):
        publication = self.config["publication_and_tool"]
        self.assertEqual(publication["github_pages"]["root"], "docs")
        self.assertEqual(publication["github_pages"]["map_engine"], "ArcGIS Maps SDK for JavaScript")
        self.assertEqual(publication["inference_tool"]["entrypoint"], "src/predict_direction1.py")
        self.assertIn("UNRUN notebook", publication["paper"]["minimum_reproducibility_material"])
        self.assertIn("verified RUNNED notebook", publication["paper"]["minimum_reproducibility_material"])

    def test_setup_audit_passes_without_large_data(self):
        audit = build_audit(verify_checkpoints=False)
        expected_status = (
            audit["empirical_fallback"]["status"]
            if audit["empirical_fallback"] is not None
            else (
                audit["geometry_gate"]["status"]
                if audit["geometry_gate"] is not None
                else (
                    "ready_for_viability_gate"
                    if audit["datasets"]["smoke"]["available"]
                    else "ready_for_smoke_download"
                )
            )
        )
        self.assertEqual(audit["status"], expected_status)
        self.assertEqual(audit["errors"], [])
        self.assertEqual(audit["upstream"]["direction3_status"], "completed")


if __name__ == "__main__":
    unittest.main()
