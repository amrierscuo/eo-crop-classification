from __future__ import annotations

import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Direction1TempCNNVersusRFBootstrapTests(unittest.TestCase):
    def test_frozen_common_cell_count(self):
        config = json.loads(
            (
                PROJECT_ROOT
                / "configs"
                / "direction1_tempcnn_vs_rf_bootstrap_v1.json"
            ).read_text(encoding="utf-8")
        )
        expected = 3 * 3 * len(config["common_views"]) * 4
        self.assertEqual(expected, 108)
        self.assertEqual(config["expected_comparison_rows"], 108)


if __name__ == "__main__":
    unittest.main()
