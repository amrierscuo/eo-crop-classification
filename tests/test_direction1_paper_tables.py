from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from build_direction1_paper_tables import effect_summary  # noqa: E402


class Direction1PaperTableTests(unittest.TestCase):
    def test_effect_summary_counts_direction_and_intervals(self):
        frame = pd.DataFrame(
            {
                "group": ["a", "a", "a"],
                "point_delta": [-0.2, 0.1, -0.1],
                "ci95_low": [-0.3, -0.1, -0.2],
                "ci95_high": [-0.1, 0.2, 0.0],
                "ci_excludes_zero": [True, False, False],
            }
        )
        result = effect_summary(frame, ["group"]).iloc[0]
        self.assertEqual(int(result["comparisons"]), 3)
        self.assertEqual(int(result["positive_point_deltas"]), 1)
        self.assertEqual(int(result["negative_point_deltas"]), 2)
        self.assertEqual(int(result["ci95_negative"]), 1)


if __name__ == "__main__":
    unittest.main()
