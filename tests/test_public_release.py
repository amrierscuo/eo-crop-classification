from __future__ import annotations

import csv
import hashlib
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "SOURCE_MANIFEST.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


class PublicReleaseTests(unittest.TestCase):
    def test_public_manifest_files_sizes_and_hashes(self):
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
            path = PROJECT_ROOT / relative
            self.assertTrue(path.is_file(), row["Path"])
            self.assertEqual(path.stat().st_size, int(row["Bytes"]), row["Path"])
            self.assertEqual(sha256(path), row["SHA256"], row["Path"])


if __name__ == "__main__":
    unittest.main()
