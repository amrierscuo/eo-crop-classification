from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_paired_bootstrap import (  # noqa: E402
    macro_f1_from_counts,
    unit_class_counts,
)


class Direction1PairedBootstrapTests(unittest.TestCase):
    def test_counts_recover_perfect_macro_f1(self):
        truth = np.arange(1, 19, dtype=np.int16)
        units = np.arange(18) % 3
        true, predicted, true_positive = unit_class_counts(
            units, truth, truth, unit_count=3
        )
        score = macro_f1_from_counts(
            true.sum(axis=0), predicted.sum(axis=0), true_positive.sum(axis=0)
        )
        self.assertEqual(float(score), 1.0)

    def test_one_wrong_prediction_reduces_score(self):
        truth = np.arange(1, 19, dtype=np.int16)
        prediction = truth.copy()
        prediction[0] = 2
        counts = unit_class_counts(np.zeros(18), truth, prediction, unit_count=1)
        score = macro_f1_from_counts(*(value.sum(axis=0) for value in counts))
        self.assertLess(float(score), 1.0)


if __name__ == "__main__":
    unittest.main()
