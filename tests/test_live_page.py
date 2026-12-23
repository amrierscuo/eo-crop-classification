from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIVE = PROJECT_ROOT / "site" / "live"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import build_live_page_data as builder  # noqa: E402


class LivePageTests(unittest.TestCase):
    def test_data_match_the_published_features(self):
        text = (LIVE / "data.js").read_text("utf-8")
        data = json.loads(re.search(r"const DATA = (.*);", text).group(1))
        for name, source in builder.AREAS.items():
            self.assertEqual(data[name], builder.build_area(PROJECT_ROOT, *source), name)
        self.assertEqual({name: len(area["fields"]) for name, area in data.items()}, {"mainland": 1183, "island": 1050})

    def test_results_cover_every_choice(self):
        text = (LIVE / "results.js").read_text("utf-8")
        results = json.loads(re.search(r"const RESULTS = (\{.*\});", text, re.S).group(1))
        self.assertEqual(len(results), 24)
        for key, rows in results.items():
            self.assertEqual(len(rows), 12, key)

    def test_page_works_offline(self):
        for name in ("index.html", "style.css", "app.js", "models.js"):
            text = (LIVE / name).read_text("utf-8")
            self.assertNotRegex(text, r"(?:src|import|fetch|url)\s*[=(]\s*[\"']?https?:", name)


if __name__ == "__main__":
    unittest.main()
