from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_grid_roundtrip import apply_grid_condition  # noqa: E402


ROW = {
    "native_crs": "EPSG:32631",
    "native_x_origin": 500000.0,
    "native_y_origin": 5500000.0,
    "native_pixel_width": 10.0,
    "native_pixel_height": -10.0,
    "l93_x_origin": 700000.0,
    "l93_y_origin": 6600000.0,
    "l93_pixel_width": 10.0,
    "l93_pixel_height": -10.0,
    "l93_width": 20,
    "l93_height": 20,
}


class Direction1GridRoundtripTests(unittest.TestCase):
    def test_native_condition_is_bitwise_identity(self):
        source = np.arange(64, dtype=np.int16).reshape(8, 8)
        result = apply_grid_condition(
            source, ROW, condition="native_reference", categorical=False
        )
        self.assertTrue(np.array_equal(source, result))
        self.assertIsNot(source, result)

    def test_unknown_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_grid_condition(
                np.zeros((8, 8), dtype=np.uint8),
                ROW,
                condition="unknown",
                categorical=True,
            )


if __name__ == "__main__":
    unittest.main()
