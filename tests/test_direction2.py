from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction2_core import (  # noqa: E402
    FTWRwandaDataset,
    boundary_metrics,
    fuse_teacher_and_boundary,
    masked_boundary_loss,
    object_core_metrics,
)
from download_direction2_data import build_parts  # noqa: E402


class Direction2DownloadTests(unittest.TestCase):
    def test_range_parts_are_contiguous_and_complete(self):
        parts = build_parts(10, 4, Path("unused-test-parts"))
        self.assertEqual([(part.start, part.end, part.size) for part in parts], [(0, 3, 4), (4, 7, 4), (8, 9, 2)])


class Direction2MetricTests(unittest.TestCase):
    def test_tolerance_recovers_one_pixel_shift(self):
        truth = np.zeros((7, 7), dtype=bool)
        prediction = np.zeros_like(truth)
        truth[3, 2:5] = True
        prediction[4, 2:5] = True
        valid = np.ones_like(truth)
        self.assertEqual(boundary_metrics(truth, prediction, valid, 0)["f1"], 0.0)
        self.assertEqual(boundary_metrics(truth, prediction, valid, 1)["f1"], 1.0)

    def test_ignore_pixels_do_not_contribute_to_loss(self):
        logits = torch.zeros((1, 1, 2, 2), requires_grad=True)
        target = torch.tensor([[[1, 0], [-1, -1]]])
        loss_a, _ = masked_boundary_loss(logits, target, pos_weight=1.0)
        changed = logits.detach().clone()
        changed[0, 0, 1, :] = 100.0
        changed.requires_grad_(True)
        loss_b, _ = masked_boundary_loss(changed, target, pos_weight=1.0)
        self.assertAlmostEqual(float(loss_a.detach()), float(loss_b.detach()), places=7)

    def test_fusion_threshold_is_calibrated_to_half(self):
        teacher = np.zeros((3, 1, 2), dtype=np.float32)
        teacher[1] = 1.0
        boundary = np.asarray([[0.29, 0.31]], dtype=np.float32)
        fused = fuse_teacher_and_boundary(teacher, boundary, decision_threshold=0.30)
        prediction = np.argmax(fused, axis=0)
        self.assertEqual(prediction.tolist(), [[1, 2]])

    def test_object_core_perfect_match(self):
        semantic = np.full((8, 8), 3, dtype=np.uint8)
        semantic[1:4, 1:4] = 1
        semantic[4:7, 4:7] = 1
        instance = np.zeros((8, 8), dtype=np.int64)
        instance[1:4, 1:4] = 10
        instance[4:7, 4:7] = 20
        metrics = object_core_metrics(instance, semantic, semantic, minimum_area_pixels=1)
        self.assertEqual(metrics["object_f1"], 1.0)
        self.assertEqual(metrics["matched_objects"], 2)


class Direction2DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = PROJECT_ROOT / "data" / "direction2" / "ftw" / "rwanda"

    def test_frozen_split_counts(self):
        expected = {"train": 57, "val": 6, "test": 7}
        for split, count in expected.items():
            self.assertEqual(len(FTWRwandaDataset(self.root, split)), count)

    def test_channel_and_presence_only_contract(self):
        sample = FTWRwandaDataset(self.root, "test", "stacked")[0]
        self.assertEqual(tuple(sample["image"].shape), (8, 256, 256))
        self.assertTrue(set(torch.unique(sample["semantic"]).tolist()).issubset({0, 1, 2, 3}))
        self.assertTrue(torch.any(sample["boundary_target"] == -1))


if __name__ == "__main__":
    unittest.main()
