from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from build_direction1_classification_support import common_support  # noqa: E402


class Direction1ClassificationSupportTests(unittest.TestCase):
    def test_common_support_requires_every_geometry_condition(self):
        conditions = ["teacher", "single", "two"]
        rows = []
        for condition_index, condition in enumerate(conditions, start=1):
            rows.extend(
                [
                    {
                        "condition": condition,
                        "patch_id": 10,
                        "reference_instance_id": 1,
                        "reference_area_pixels": 20,
                        "crop_class": 3,
                        "matched_predicted_instance_id": condition_index,
                        "candidate_assigned_iou": 0.7,
                        "matched": True,
                    },
                    {
                        "condition": condition,
                        "patch_id": 10,
                        "reference_instance_id": 2,
                        "reference_area_pixels": 30,
                        "crop_class": 4,
                        "matched_predicted_instance_id": condition_index + 10,
                        "candidate_assigned_iou": 0.6,
                        "matched": condition != "two",
                    },
                ]
            )
        folds = pd.DataFrame(
            {
                "patch_id": [10],
                "official_fold": [1],
                "spatial_fold_1000m": [2],
            }
        )
        result = common_support(pd.DataFrame(rows), folds, conditions)
        self.assertEqual(result["sample_id"].tolist(), ["10:1"])
        self.assertEqual(result["oracle_instance_id"].tolist(), [1])
        self.assertEqual(result["predicted_instance_id__two"].tolist(), [3])
        self.assertEqual(result["spatial_fold_1000m"].tolist(), [2])


if __name__ == "__main__":
    unittest.main()
