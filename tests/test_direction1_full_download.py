from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from download_direction1_pastis_r import safe_destination  # noqa: E402


class Direction1FullDownloadTests(unittest.TestCase):
    def test_safe_destination_accepts_member_inside_root(self):
        root = PROJECT_ROOT / "tests" / "safe_destination_root"
        self.assertEqual(
            safe_destination(root, "PASTIS-R/metadata.geojson"),
            (root / "PASTIS-R" / "metadata.geojson").resolve(),
        )

    def test_safe_destination_rejects_zip_traversal(self):
        root = PROJECT_ROOT / "tests" / "safe_destination_root"
        with self.assertRaises(ValueError):
            safe_destination(root, "../outside.txt")


if __name__ == "__main__":
    unittest.main()
