from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_feature_extraction import (  # noqa: E402
    month_axis,
    monthly_composite,
    parcel_monthly_mean,
)


class Direction1FeatureExtractionTests(unittest.TestCase):
    def test_monthly_composite_uses_fixed_axis_and_presence(self):
        dates = [20180901, 20180920, 20181101]
        months = month_axis([dates])
        self.assertEqual(months, ["2018-09", "2018-10", "2018-11"])
        array = np.asarray([1.0, 3.0, 9.0], dtype=np.float32).reshape(3, 1, 1, 1)
        composite, presence = monthly_composite(array, dates, months)
        self.assertEqual(composite[:, 0, 0, 0].tolist(), [2.0, 0.0, 9.0])
        self.assertEqual(presence.tolist(), [1, 0, 1])

    def test_parcel_mean_and_vanished_mask(self):
        cube = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, :2] = True
        self.assertEqual(float(parcel_monthly_mean(cube, mask)[0, 0]), 0.5)
        self.assertTrue(np.isnan(parcel_monthly_mean(cube, np.zeros_like(mask))).all())


if __name__ == "__main__":
    unittest.main()
