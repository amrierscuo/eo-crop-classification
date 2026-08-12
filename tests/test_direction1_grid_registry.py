from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direction1_grid_registry import (  # noqa: E402
    aligned_window,
    block_diagnostics,
    block_indices,
    lambert93_anchor,
    stratified_group_folds,
    tile_utm_crs,
)


class Direction1GridRegistryTests(unittest.TestCase):
    def test_pastis_tiles_map_to_northern_utm(self):
        self.assertEqual(tile_utm_crs("t30uxv"), "EPSG:32630")
        self.assertEqual(tile_utm_crs("t32ulu"), "EPSG:32632")
        with self.assertRaises(ValueError):
            tile_utm_crs("bad")

    def test_anchor_and_window_snap_outward(self):
        origin_x, origin_y = lambert93_anchor((103.2, 201.0, 246.0, 359.1))
        self.assertEqual((origin_x, origin_y), (100.0, 360.0))
        window = aligned_window((103.2, 201.0, 246.0, 359.1), origin_x, origin_y)
        self.assertEqual(window["column_offset"], 0)
        self.assertEqual(window["row_offset"], 0)
        self.assertEqual(window["width"], 15)
        self.assertEqual(window["height"], 16)

    def test_block_indices_use_north_up_tile_anchor(self):
        columns, rows = block_indices(
            np.asarray([100.0, 1099.9]),
            np.asarray([5000.0, 4000.1]),
            100.0,
            5000.0,
            1000.0,
        )
        self.assertEqual(columns.tolist(), [0, 0])
        self.assertEqual(rows.tolist(), [0, 0])
        with self.assertRaises(ValueError):
            block_indices(np.asarray([0.0]), np.asarray([0.0]), 0.0, 0.0, 0.0)

    def test_diagnostics_detect_cross_fold_group(self):
        registry = pd.DataFrame(
            {
                "patch_id": [1, 2, 3],
                "official_fold": [1, 2, 2],
                "block_5000m_id": ["a", "a", "b"],
            }
        )
        result = block_diagnostics(registry, [5000])["5000m"]
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["cross_official_fold_groups"], 1)
        self.assertEqual(result["patches_in_cross_official_fold_groups"], 2)
        self.assertFalse(result["official_folds_are_group_safe"])

    def test_stratified_folds_never_split_groups_and_are_repeatable(self):
        labels = np.asarray([1, 1, 2, 2, 1, 2, 1, 2, 1, 2])
        groups = np.asarray(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
        first = stratified_group_folds(labels, groups, seed=17, fold_count=5)
        second = stratified_group_folds(labels, groups, seed=17, fold_count=5)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(groups))
        self.assertEqual(set(first.values()), {1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
