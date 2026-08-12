from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from consolidate_direction1_features import validate_sample_pairing  # noqa: E402


class Direction1ModelMatrixTests(unittest.TestCase):
    def test_pairing_detects_complete_unique_cells(self):
        rows = [
            {
                "sample_id": "1:2",
                "geometry_condition": geometry,
                "grid_condition": grid,
                "crop_class": 3,
                "patch_id": 1,
            }
            for geometry in (
                "oracle_reference_instances",
                "empirical_rwanda_teacher",
                "empirical_rwanda_single_date",
                "empirical_rwanda_two_date",
            )
            for grid in (
                "native_reference",
                "lambert93_roundtrip_nearest",
                "lambert93_roundtrip_bilinear",
            )
        ]
        result = validate_sample_pairing(pd.DataFrame(rows))
        self.assertTrue(result["passed"])
        self.assertEqual(result["minimum_cells_per_sample"], 12)
        duplicate = pd.DataFrame([*rows, rows[0]])
        self.assertFalse(validate_sample_pairing(duplicate)["passed"])


if __name__ == "__main__":
    unittest.main()
