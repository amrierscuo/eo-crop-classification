from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_geometry_gate import (  # noqa: E402
    MODEL_BAND_INDICES,
    instance_match_records,
    prepare_direction2_inputs,
    reference_geometry,
    select_temporal_observations,
)


class Direction1GateTests(unittest.TestCase):
    def test_temporal_selection_uses_both_halves_and_quality_first(self):
        image = np.full((8, 10, 4, 4), 1000.0, dtype=np.float32)
        image[1, MODEL_BAND_INDICES[0], 0, 0] = 0
        image[5, MODEL_BAND_INDICES[0], 0, 0] = 0
        selected = select_temporal_observations(image, range(20180101, 20180109))
        self.assertEqual(selected["window_a_index"], 2)
        self.assertEqual(selected["window_b_index"], 6)
        self.assertLess(selected["window_a_index"], 4)
        self.assertGreaterEqual(selected["window_b_index"], 4)

    def test_input_order_is_late_rgbi_then_early_rgbi(self):
        image = np.zeros((4, 10, 2, 2), dtype=np.float32)
        for time in range(4):
            for band in range(10):
                image[time, band] = 100 * time + band
        selected = {"window_a_index": 1, "window_b_index": 3}
        single, stacked = prepare_direction2_inputs(image, selected, reflectance_divisor=1)
        expected_late = [302, 301, 300, 306]
        expected_early = [102, 101, 100, 106]
        self.assertEqual(single[:, 0, 0].tolist(), expected_late)
        self.assertEqual(stacked[:, 0, 0].tolist(), expected_late + expected_early)

    def test_white_cloud_proxy_is_not_selected_when_clear_date_exists(self):
        image = np.full((8, 10, 4, 4), 1000.0, dtype=np.float32)
        image[2, list(MODEL_BAND_INDICES)] = 5000.0
        image[6, list(MODEL_BAND_INDICES)] = 5000.0
        selected = select_temporal_observations(image, range(20180101, 20180109))
        self.assertEqual(selected["window_a_index"], 1)
        self.assertEqual(selected["window_b_index"], 5)
        self.assertEqual(selected["window_a_quality_score"], 0.0)
        self.assertEqual(selected["window_b_quality_score"], 0.0)

    def test_reference_geometry_marks_inner_boundaries_and_void(self):
        instance = np.zeros((5, 5), dtype=np.int32)
        instance[1:4, 1:4] = 7
        semantic = np.zeros((5, 5), dtype=np.uint8)
        semantic[1:4, 1:4] = 2
        semantic[0, 0] = 19
        filtered, geometry = reference_geometry(instance, semantic)
        self.assertEqual(filtered[2, 2], 7)
        self.assertEqual(geometry[2, 2], 1)
        self.assertEqual(geometry[1, 1], 2)
        self.assertEqual(geometry[0, 0], 3)

    def test_perfect_instance_matching(self):
        reference = np.zeros((6, 6), dtype=np.int32)
        reference[1:3, 1:3] = 5
        reference[3:5, 3:5] = 9
        semantic = np.zeros_like(reference)
        semantic[reference == 5] = 2
        semantic[reference == 9] = 4
        records, summary = instance_match_records(reference, reference.copy(), semantic)
        self.assertEqual(summary["matched_objects"], 2)
        self.assertEqual(summary["object_f1"], 1.0)
        self.assertTrue(all(record["matched"] for record in records))
        self.assertEqual({record["crop_class"] for record in records}, {2, 4})


if __name__ == "__main__":
    unittest.main()
