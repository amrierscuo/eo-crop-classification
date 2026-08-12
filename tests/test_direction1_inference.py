from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_inference import (  # noqa: E402
    prepare_external_branch,
    summarize_ensemble,
    validate_input_arrays,
)


class Direction1InferenceTests(unittest.TestCase):
    def test_input_contract_rejects_nonzero_missing_sensor_features(self):
        features = np.zeros((2, 16, 16), dtype=np.float32)
        presence = np.ones((2, 16, 3), dtype=np.uint8)
        presence[0, 0, 0] = 0
        features[0, 0, 0] = 1.0
        with self.assertRaises(ValueError):
            validate_input_arrays(features, presence)

    def test_external_branch_appends_presence_and_preserves_missing_zero(self):
        features = np.zeros((2, 16, 2), dtype=np.float32)
        features[:, :, 0] = 2.0
        features[:, :, 1] = 4.0
        presence = np.ones((2, 16, 1), dtype=np.uint8)
        presence[0, 0, 0] = 0
        features[0, 0] = 0
        branch = {
            "feature_channels": [0, 1],
            "presence_sensors": [0],
            "feature_sensor_map": [0, 0],
        }
        result = prepare_external_branch(
            features,
            presence,
            branch,
            (np.asarray([2.0, 4.0]), np.asarray([1.0, 2.0])),
        )
        self.assertEqual(result.shape, (2, 16, 3))
        self.assertEqual(result[0, 0].tolist(), [0.0, 0.0, 0.0])

    def test_ensemble_summary_probabilities_and_agreement(self):
        probabilities = np.zeros((5, 2, 18), dtype=np.float32)
        probabilities[:, :, 0] = 0.75
        probabilities[:, :, 1:] = 0.25 / 17
        result = summarize_ensemble(probabilities)
        self.assertEqual(result.predicted_class.tolist(), [1, 1])
        self.assertTrue(np.allclose(result.mean_probability.sum(axis=1), 1.0))
        self.assertEqual(result.fold_vote_agreement.tolist(), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
