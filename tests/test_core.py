from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compare_lane_b_features import summarize  # noqa: E402
from evaluate_lane_b_spatial_cv import (  # noqa: E402
    spatial_groups,
    train_median_impute,
)
from fetch_lane_b_v3_extended_bands import (  # noqa: E402
    data_api_params,
    mask_and_stack,
)
from lane_b_split_registry import (  # noqa: E402
    build_fold_assignments,
    validate_fold_assignment,
    write_registry,
)
from recompute_raster_features import align_bounds, _north_up_window  # noqa: E402
from select_lane_b_scenes import select_item  # noqa: E402
from select_lane_b_scenes_by_local_scl import select_monotonic_scenes  # noqa: E402
from verify_geometry_only import (  # noqa: E402
    signed_metric_delta,
    verify_pairs,
)


class GeometryOnlyTests(unittest.TestCase):
    def test_exact_pair_passes(self):
        features = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        labels = np.array([1, 2], dtype=np.int64)
        report = verify_pairs(
            {
                "features": (features, features.copy()),
                "labels": (labels, labels.copy()),
            }
        )
        self.assertTrue(report["passed"])

    def test_one_value_difference_fails(self):
        reference = np.arange(6, dtype=np.float32)
        alternative = reference.copy()
        alternative[-1] += 0.25
        report = verify_pairs({"features": (reference, alternative)})
        self.assertFalse(report["passed"])
        self.assertEqual(
            report["comparisons"][0]["max_abs_difference"],
            0.25,
        )

    def test_dtype_difference_fails_bitwise_requirement(self):
        reference = np.array([1, 2], dtype=np.int32)
        alternative = reference.astype(np.int64)
        report = verify_pairs({"labels": (reference, alternative)})
        self.assertFalse(report["passed"])

    def test_signed_delta_has_no_forced_sign(self):
        positive = signed_metric_delta(0.75, 0.80)
        self.assertAlmostEqual(positive["signed"], 0.05)
        self.assertAlmostEqual(positive["absolute"], 0.05)
        self.assertAlmostEqual(signed_metric_delta(0.80, 0.75)["signed"], -0.05)


class LaneBHelpersTests(unittest.TestCase):
    def test_bounds_snap_outward_to_declared_origin(self):
        self.assertEqual(
            align_bounds((3.0, 7.0, 28.0, 31.0), 10.0, 0.0, 0.0),
            (0.0, 0.0, 30.0, 40.0),
        )

    def test_feature_summary_uses_alternative_minus_reference(self):
        reference = np.zeros((2, 2, 1), dtype=np.float32)
        alternative = np.ones((2, 2, 1), dtype=np.float32)
        report = summarize(reference, alternative)
        self.assertEqual(report["mean_signed_difference"], 1.0)
        self.assertEqual(report["mean_absolute_difference"], 1.0)
        self.assertEqual(report["per_band"][0]["paired_values"], 4)

    def test_north_up_window_is_computed_without_matrix_solve(self):
        from rasterio.transform import from_origin

        window = _north_up_window(
            (110.0, 160.0, 140.0, 190.0),
            from_origin(100.0, 200.0, 10.0, 10.0),
        )
        self.assertEqual(
            (window.col_off, window.row_off, window.width, window.height),
            (1.0, 1.0, 3.0, 3.0),
        )

    def test_imputation_uses_training_medians_only(self):
        train = np.array([[1.0, np.nan], [3.0, 10.0], [5.0, 20.0]])
        test = np.array([[np.nan, np.nan], [99.0, 1000.0]])
        train_filled, test_filled, medians = train_median_impute(train, test)
        np.testing.assert_array_equal(medians, np.array([3.0, 15.0]))
        np.testing.assert_array_equal(test_filled[0], medians)
        self.assertFalse(np.isnan(train_filled).any())
        self.assertFalse(np.isnan(test_filled).any())

    def test_spatial_groups_use_absolute_two_kilometre_blocks(self):
        import geopandas as gpd
        from shapely.geometry import Point

        parcels = gpd.GeoDataFrame(
            geometry=[Point(100.0, 100.0), Point(1999.0, 1999.0), Point(2001.0, 100.0)],
            crs="EPSG:2154",
        )
        groups = spatial_groups(parcels, 2000.0)
        np.testing.assert_array_equal(groups, np.array(["0_0", "0_0", "1_0"]))

    def test_spatial_groups_reject_nonpositive_block_size(self):
        import geopandas as gpd
        from shapely.geometry import Point

        parcels = gpd.GeoDataFrame(geometry=[Point(0.0, 0.0)], crs="EPSG:2154")
        with self.assertRaises(ValueError):
            spatial_groups(parcels, 0.0)

    def test_frozen_fold_assignments_are_deterministic(self):
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
        first = build_fold_assignments(labels, groups, seeds=[101], fold_count=5)
        second = build_fold_assignments(labels, groups, seeds=[101], fold_count=5)
        self.assertEqual(first, second)
        self.assertEqual(sorted(set(first[0]["fold_by_parcel"])), list(range(5)))

    def test_frozen_assignment_rejects_group_leakage(self):
        groups = np.array(["a", "a", "b", "b"])
        with self.assertRaises(ValueError):
            validate_fold_assignment(groups, np.array([0, 1, 0, 1]), 2)

    def test_frozen_registry_refuses_overwrite(self):
        output = PROJECT_ROOT / ".test_frozen_registry.json"
        try:
            write_registry({"version": "one"}, output)
            write_registry({"version": "one"}, output)
            with self.assertRaises(FileExistsError):
                write_registry({"version": "two"}, output)
        finally:
            if output.is_file():
                output.unlink()

    def test_extended_band_stack_applies_scl_and_order(self):
        bands = {
            "B02": np.array([[10.0, 20.0]]),
            "B05": np.array([[30.0, 40.0]]),
        }
        stack = mask_and_stack(bands, np.array([[4, 8]]), ["B05", "B02"], [4, 5, 6, 7])
        np.testing.assert_array_equal(
            stack,
            np.array([[[30, 0]], [[10, 0]]], dtype=np.uint16),
        )

    def test_data_api_params_keep_asset_order_and_kernel(self):
        params = data_api_params(
            "item", ["B05", "B11"], target_crs="EPSG:32630", resampling="bilinear"
        )
        self.assertEqual(
            [value for key, value in params if key == "assets"], ["B05", "B11"]
        )
        self.assertIn(("resampling", "bilinear"), params)

    def test_all_lane_b_configs_are_valid_json(self):
        import json

        configs = PROJECT_ROOT / "configs"
        for path in configs.glob("lane_b*.json"):
            with self.subTest(path=path.name):
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertIn("version", payload)

    def test_scene_coverage_threshold_is_explicit(self):
        from datetime import datetime, timezone

        import geopandas as gpd
        from shapely.geometry import Point, box, mapping

        points = gpd.GeoSeries([Point(1, 1), Point(2, 2), Point(4, 4)], crs="EPSG:4326")
        feature = {
            "id": "scene",
            "geometry": mapping(box(0, 0, 3, 3)),
            "properties": {
                "datetime": "2017-04-01T00:00:00Z",
                "eo:cloud_cover": 10.0,
            },
        }
        selected = select_item(
            [feature],
            points,
            datetime(2017, 4, 1, tzinfo=timezone.utc),
            minimum_coverage_fraction=2 / 3,
        )
        self.assertEqual(selected["lane_b:covered_parcel_points"], 2)
        with self.assertRaises(RuntimeError):
            select_item(
                [feature],
                points,
                datetime(2017, 4, 1, tzinfo=timezone.utc),
                minimum_coverage_fraction=1.0,
            )

    def test_local_scl_selection_prefers_clear_nearby_scenes(self):
        from datetime import date

        candidates = [
            {"date": "2017-03-31", "item_id": "clear-a", "local_valid_fraction": 0.99},
            {"date": "2017-04-01", "item_id": "cloudy-a", "local_valid_fraction": 0.10},
            {"date": "2017-04-09", "item_id": "clear-b", "local_valid_fraction": 0.95},
            {"date": "2017-04-10", "item_id": "cloudy-b", "local_valid_fraction": 0.10},
        ]
        selected = select_monotonic_scenes(
            candidates,
            [date(2017, 4, 1), date(2017, 4, 10)],
            maximum_deviation_days=3,
            minimum_spacing_days=3,
            quality_cost_weight=100,
            date_cost_per_day=0.35,
        )
        self.assertEqual([item["item_id"] for item in selected], ["clear-a", "clear-b"])


if __name__ == "__main__":
    unittest.main()
