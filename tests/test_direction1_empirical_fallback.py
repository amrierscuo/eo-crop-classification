from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_empirical_fallback import (  # noqa: E402
    AREA_STRATA,
    describe_condition_tile,
    fit_empirical_model,
    generate_perturbed_instances,
    recipe_mask,
    stable_uniform,
)


class Direction1EmpiricalFallbackTests(unittest.TestCase):
    def test_stable_uniform_is_repeatable_and_keyed(self):
        first = stable_uniform(17, "patch", 3, "support")
        self.assertEqual(first, stable_uniform(17, "patch", 3, "support"))
        self.assertNotEqual(first, stable_uniform(17, "patch", 4, "support"))
        self.assertGreaterEqual(first, 0.0)
        self.assertLess(first, 1.0)

    def test_recipe_mask_transfers_area_and_match_side(self):
        reference = np.zeros((24, 24), dtype=bool)
        reference[7:15, 8:16] = True
        valid = np.ones_like(reference)
        recipe = {
            "active": True,
            "iou": 0.62,
            "area_ratio": 1.0,
            "dy_normalized": 0.1,
            "dx_normalized": -0.1,
        }
        limits = {
            "area_ratio": [0.1, 4.0],
            "dy_normalized": [-1.0, 1.0],
            "dx_normalized": [-1.0, 1.0],
        }
        matched = recipe_mask(reference, valid, recipe, True, limits)
        self.assertEqual(int(matched.sum()), int(reference.sum()))
        intersection = int((matched & reference).sum())
        union = int((matched | reference).sum())
        self.assertGreaterEqual(intersection / union, 0.5)

        missed = recipe_mask(reference, valid, {**recipe, "iou": 0.3}, False, limits)
        intersection = int((missed & reference).sum())
        union = int((missed | reference).sum())
        self.assertLess(intersection / union, 0.5)

    def test_fit_and_generation_are_deterministic(self):
        reference = np.zeros((32, 32), dtype=np.int32)
        reference[3:9, 3:9] = 1
        reference[12:20, 4:12] = 2
        reference[8:20, 19:29] = 3
        predicted = reference.copy()
        valid = np.ones(reference.shape, dtype=bool)
        tile = describe_condition_tile(reference, predicted, valid, "tile")
        model = fit_empirical_model([tile], "condition")
        self.assertEqual(model["support"]["matched_objects"], 3)
        self.assertEqual(len(model["match_rates"]), len(AREA_STRATA))
        edges = [36.0, 50.0, 80.0, 120.0]
        first, first_summary = generate_perturbed_instances(
            reference, valid, model, edges, 99, "target"
        )
        second, second_summary = generate_perturbed_instances(
            reference, valid, model, edges, 99, "target"
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(first_summary["generated_predicted_objects"], 3)


if __name__ == "__main__":
    unittest.main()
