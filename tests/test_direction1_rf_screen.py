from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_rf_screen import (  # noqa: E402
    classification_metrics,
    validate_oof_coverage,
    view_matrix,
)


class Direction1RFScreenTests(unittest.TestCase):
    def test_view_matrix_keeps_feature_and_presence_order(self):
        features = np.arange(2 * 1 * 1 * 2 * 3, dtype=np.float32).reshape(2, 1, 1, 2, 3)
        presence = np.arange(2 * 2 * 2, dtype=np.uint8).reshape(2, 2, 2)
        result = view_matrix(
            features,
            presence,
            np.asarray([1]),
            0,
            0,
            {"feature_channels": [0, 2], "presence_sensors": [1]},
        )
        self.assertEqual(result.tolist(), [[6.0, 8.0, 9.0, 11.0, 5.0, 7.0]])

    def test_metrics_and_oof_coverage(self):
        metrics = classification_metrics(
            np.arange(1, 19), np.arange(1, 19)
        )
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertTrue(
            validate_oof_coverage([np.asarray([0, 2]), np.asarray([1, 3])], 4)["passed"]
        )
        self.assertFalse(
            validate_oof_coverage([np.asarray([0, 1]), np.asarray([1, 2])], 3)["passed"]
        )


if __name__ == "__main__":
    unittest.main()
