from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


class Direction1TempCNNBootstrapTests(unittest.TestCase):
    def test_frozen_comparison_count(self):
        config = json.loads(
            (PROJECT_ROOT / "configs" / "direction1_tempcnn_bootstrap_v1.json").read_text(
                encoding="utf-8"
            )
        )
        geometry = 3 * 3 * 4 * 3
        grid = 3 * 4 * 4 * 2
        view = 3 * 3 * 4 * 3
        fusion_strategy = 3 * 3 * 4
        self.assertEqual(geometry + grid + view + fusion_strategy, 348)
        self.assertEqual(config["expected_comparison_rows"], 348)


if __name__ == "__main__":
    unittest.main()
