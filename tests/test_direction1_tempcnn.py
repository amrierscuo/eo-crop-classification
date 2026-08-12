from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_tempcnn import (  # noqa: E402
    FeatureFusionTempCNN,
    SingleTempCNN,
    fit_present_normalizer,
    transform_present_features,
)


ARCHITECTURE = {
    "hidden_channels": 8,
    "embedding_channels": 8,
    "kernel_size": 3,
    "dropout": 0.1,
    "classes": 18,
}


class Direction1TempCNNTests(unittest.TestCase):
    def test_normalization_uses_present_values_and_preserves_missing_zero(self):
        features = np.asarray([[[1.0], [100.0]], [[3.0], [200.0]]], dtype=np.float32)
        presence = np.asarray([[[1], [0]], [[1], [0]]], dtype=np.uint8)
        means, scales = fit_present_normalizer(features, presence, [0])
        self.assertEqual(float(means[0]), 2.0)
        transformed = transform_present_features(features, presence, [0], means, scales)
        self.assertEqual(transformed[:, 1, 0].tolist(), [0.0, 0.0])

    def test_model_shapes(self):
        single = SingleTempCNN(5, ARCHITECTURE)
        self.assertEqual(tuple(single(torch.zeros(4, 16, 5)).shape), (4, 18))
        fusion = FeatureFusionTempCNN(5, 4, ARCHITECTURE)
        self.assertEqual(
            tuple(fusion(torch.zeros(4, 16, 5), torch.zeros(4, 16, 4)).shape),
            (4, 18),
        )


if __name__ == "__main__":
    unittest.main()
