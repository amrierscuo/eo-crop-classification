from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_direction1_tempcnn_primary import (  # noqa: E402
    outer_split_indices,
    task_definitions,
    valid_checkpoint,
)


class Direction1TempCNNPrimaryTests(unittest.TestCase):
    def test_frozen_task_count_and_nested_split(self):
        config = json.loads(
            (PROJECT_ROOT / "configs" / "direction1_tempcnn_primary_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(task_definitions(config)), 180)
        samples = pd.DataFrame({"fold": np.tile(np.arange(1, 6), 4)})
        train, validation, test, validation_fold = outer_split_indices(samples, "fold", 5)
        self.assertEqual(validation_fold, 1)
        self.assertTrue(set(train).isdisjoint(validation))
        self.assertTrue(set(train).isdisjoint(test))
        self.assertTrue(set(validation).isdisjoint(test))
        self.assertEqual(len(train) + len(validation) + len(test), len(samples))

    def test_invalid_checkpoint_is_rejected(self):
        missing_root = PROJECT_ROOT / "notebook_outputs" / "intentionally_missing_checkpoint"
        self.assertFalse(
            valid_checkpoint(
                missing_root / "checkpoint.json",
                missing_root / "prediction.npz",
                missing_root / "model.pt",
                "task",
                {"a": "b"},
            )
        )


if __name__ == "__main__":
    unittest.main()
