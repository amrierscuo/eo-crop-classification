from __future__ import annotations

import csv
import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "SOURCE_MANIFEST.csv"


class PublicReleaseTests(unittest.TestCase):
    def test_public_manifest_paths_and_canonical_git_hashes(self):
        with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 880)
        names = [row["Path"] for row in rows]
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn(MANIFEST.name, names)
        for row in rows:
            relative = Path(row["Path"])
            self.assertFalse(relative.is_absolute())
            self.assertNotIn("..", relative.parts)
            self.assertTrue((PROJECT_ROOT / relative).is_file(), row["Path"])
        result = subprocess.run(
            [sys.executable, "scripts/build_public_manifest.py", "--check"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
