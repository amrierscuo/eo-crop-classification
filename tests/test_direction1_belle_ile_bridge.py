from __future__ import annotations

import unittest

import numpy as np
import torch

from src.direction1_belle_ile_bridge import (
    blend_weight,
    direct_gate_decision,
    infer_tiled_logits,
    select_temporal_pair,
    tile_starts,
)


def test_tile_starts_cover_axis_and_finish_at_last_valid_start() -> None:
    starts = tile_starts(length=1109, tile_size=256, stride=192)
    assert starts[0] == 0
    assert starts[-1] == 1109 - 256
    covered = np.zeros(1109, dtype=bool)
    for start in starts:
        covered[start : start + 256] = True
    assert covered.all()


def test_tile_starts_reject_gaps() -> None:
    try:
        tile_starts(length=1000, tile_size=128, stride=129)
    except ValueError as error:
        assert "stride cannot exceed" in str(error)
    else:
        raise AssertionError("A stride larger than the tile must be rejected")


def test_blend_weight_is_positive_and_center_weighted() -> None:
    weight = blend_weight(tile_size=32, edge_floor=0.05)
    assert weight.shape == (32, 32)
    assert np.all(weight > 0)
    assert weight[16, 16] > weight[0, 0]


def test_select_temporal_pair_uses_best_score_in_each_half() -> None:
    observations = [
        {"date": "2017-04-01", "path": "a.tif", "quality_score": 0.4},
        {"date": "2017-05-01", "path": "b.tif", "quality_score": 0.1},
        {"date": "2017-06-01", "path": "c.tif", "quality_score": 0.2},
        {"date": "2017-07-01", "path": "d.tif", "quality_score": 0.3},
        {"date": "2017-08-01", "path": "e.tif", "quality_score": 0.05},
        {"date": "2017-09-01", "path": "f.tif", "quality_score": 0.2},
    ]
    early, late = select_temporal_pair(observations)
    assert early["path"] == "b.tif"
    assert late["path"] == "e.tif"


class _SelectChannels(torch.nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values[:, :2]


def test_tiled_inference_reconstructs_non_multiple_image() -> None:
    image = np.random.default_rng(17).normal(size=(4, 51, 73)).astype(np.float32)
    output = infer_tiled_logits(
        model=_SelectChannels(),
        image=image,
        device=torch.device("cpu"),
        output_channels=2,
        tile_size=32,
        stride=21,
        batch_size=3,
    )
    np.testing.assert_allclose(output, image[:2], rtol=1e-6, atol=1e-6)


def test_direct_gate_decision_passes_only_complete_support() -> None:
    rule = {
        "minimum_matched_classification_parcels_per_condition": 3,
        "minimum_classification_match_rate_per_condition": 0.5,
        "minimum_matches_per_fold_per_condition": 1,
        "minimum_common_classification_parcels_all_conditions": 3,
        "minimum_crop_classes_with_at_least_ten_common_matches": 2,
        "authorized_next_path": "direct",
        "failed_next_path": "fallback",
    }
    conditions = [
        {
            "condition": condition,
            "matched_classification_parcels": 3,
            "classification_match_rate": 0.75,
            "minimum_matches_in_any_fold": 1,
        }
        for condition in ("teacher", "single", "two")
    ]
    common = [
        {"class_id": class_id, "fold": index % 5}
        for class_id in (0, 1)
        for index in range(10)
    ]
    decision = direct_gate_decision(conditions, common, rule)
    assert decision["passed"] is True
    assert decision["next_path"] == "direct"

    conditions[0]["minimum_matches_in_any_fold"] = 0
    failed = direct_gate_decision(conditions, common, rule)
    assert failed["passed"] is False
    assert failed["next_path"] == "fallback"


def load_tests(
    loader: unittest.TestLoader,
    standard_tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    del loader, standard_tests, pattern
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value))
    return suite
