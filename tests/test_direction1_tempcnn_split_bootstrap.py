from __future__ import annotations

import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Direction1TempCNNSplitBootstrapTests(unittest.TestCase):
    def test_frozen_comparison_count(self):
        config = json.loads(
            (
                PROJECT_ROOT
                / "configs"
                / "direction1_tempcnn_split_bootstrap_v1.json"
            ).read_text(encoding="utf-8")
        )
        cells = 3 * 4 * 4
        self.assertEqual(cells * len(config["alternative_splits"]), 96)
        self.assertEqual(config["expected_comparison_rows"], 96)


if __name__ == "__main__":
    unittest.main()
