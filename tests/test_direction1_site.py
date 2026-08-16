from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE = PROJECT_ROOT / "site"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Direction1SiteTests(unittest.TestCase):
    def test_build_audit_is_verified(self):
        audit = json.loads((SITE / "data" / "BUILD_AUDIT.json").read_text("utf-8"))
        self.assertEqual(audit["status"], "verified")
        self.assertEqual(audit["patch_features"], 2433)
        self.assertEqual(audit["block_features"], {"1000m": 2433, "5000m": 1289})
        self.assertEqual(len(audit["tiles"]), 4)

    def test_geojson_counts_coordinates_and_folds(self):
        expectations = {
            "patch_footprints.geojson": (2433, "official_fold"),
            "blocks_1000m.geojson": (2433, "fold"),
            "blocks_5000m.geojson": (1289, "fold"),
        }
        for filename, (count, fold_field) in expectations.items():
            payload = json.loads((SITE / "data" / filename).read_text("utf-8"))
            self.assertEqual(payload["type"], "FeatureCollection")
            self.assertEqual(len(payload["features"]), count)
            self.assertEqual(
                {feature["properties"][fold_field] for feature in payload["features"]},
                {1, 2, 3, 4, 5},
            )
            for feature in payload["features"]:
                for longitude, latitude in feature["geometry"]["coordinates"][0]:
                    self.assertGreaterEqual(longitude, -180)
                    self.assertLessEqual(longitude, 180)
                    self.assertGreaterEqual(latitude, -90)
                    self.assertLessEqual(latitude, 90)

    def test_one_kilometre_groups_are_singletons(self):
        payload = json.loads((SITE / "data" / "blocks_1000m.geojson").read_text("utf-8"))
        self.assertTrue(all(feature["properties"]["patch_count"] == 1 for feature in payload["features"]))

    def test_results_contract(self):
        payload = json.loads((SITE / "data" / "results.json").read_text("utf-8"))
        self.assertEqual(payload["status"], "verified_direction1_results")
        self.assertEqual(payload["summary"]["study_population"]["common_matched_parcels"], 13042)
        self.assertEqual(payload["summary"]["primary_experiment"]["fits"], 180)
        self.assertEqual(len(payload["tables"]["primary_5km_native_scores"]), 16)
        belle = payload["external_belle_ile_gate"]
        self.assertEqual(belle["status"], "direct_belle_ile_gate_failed")
        self.assertFalse(belle["passed"])
        self.assertEqual(belle["common_classification_parcels"], 1)
        self.assertEqual(len(belle["conditions"]), 3)

    def test_copied_figures_and_notebooks_are_exact(self):
        paper = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "paper_tables"
        for filename in (
            "FIGURE_01_GEOMETRY_EFFECTS_5KM_NATIVE.svg",
            "FIGURE_02_VIEW_EFFECTS_5KM_NATIVE_ORACLE.svg",
            "FIGURE_03_SPATIAL_SPLIT_EFFECTS_NATIVE_ORACLE.svg",
            "FIGURE_04_TEMPCNN_VS_RF_5KM_NATIVE_ORACLE.svg",
        ):
            self.assertEqual(sha256(paper / filename), sha256(SITE / "assets" / filename))
        belle = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "belle_ile_direct_gate"
        for filename in ("gate_summary.png", "geometry_examples.png"):
            self.assertEqual(sha256(belle / filename), sha256(SITE / "assets" / filename))
        for filename in (
            "01_Integrated_Crop_Classification_UNRUN.ipynb",
            "01_Integrated_Crop_Classification_RUNNED.ipynb",
        ):
            self.assertEqual(sha256(PROJECT_ROOT / "notebooks" / filename), sha256(SITE / "downloads" / filename))
        report = PROJECT_ROOT / "reports" / "DIRECTION1_BELLE_ILE_DIRECT_GATE_REPORT.md"
        self.assertEqual(
            sha256(report),
            sha256(SITE / "downloads" / "DIRECTION1_BELLE_ILE_DIRECT_GATE_REPORT.md"),
        )

    def test_site_uses_arcgis_without_embedded_secret(self):
        index = (SITE / "index.html").read_text("utf-8")
        app = (SITE / "app.js").read_text("utf-8")
        self.assertIn("https://js.arcgis.com/5.1/", index)
        self.assertIn("World_Imagery/MapServer", app)
        self.assertIn('id="map-tile"', index)
        self.assertIn('assets/spatial-analysis-icon.svg', index)
        self.assertTrue((SITE / "assets" / "spatial-analysis-icon.svg").is_file())
        self.assertIn(".map-message[hidden]", (SITE / "styles.css").read_text("utf-8"))
        self.assertNotIn("apiKey", app)
        self.assertNotIn("YOUR_API_KEY", index + app)

    def test_visible_copy_avoids_internal_release_language(self):
        index = (SITE / "index.html").read_text("utf-8").lower()
        app = (SITE / "app.js").read_text("utf-8").lower()
        figures = "".join(
            path.read_text("utf-8").lower() for path in (SITE / "assets").glob("FIGURE_*.svg")
        )
        for term in ("pipeline", "proxy", "pubblicabil", "build pubblica", "geometria oracle", "fold ufficial"):
            self.assertNotIn(term, index + app + figures)
        for term in ("oracle geometry", "spatial cv", "estimator contrast", "input fusion", "feature fusion"):
            self.assertNotIn(term, figures)

    def test_pages_workflow_publishes_site_directory(self):
        workflow = (PROJECT_ROOT / ".github" / "workflows" / "pages.yml").read_text("utf-8")
        self.assertIn("actions/upload-pages-artifact@v3", workflow)
        self.assertIn("tests.test_public_release tests.test_direction1_site", workflow)
        self.assertIn("node --check site/app.js", workflow)
        self.assertIn("path: site", workflow)
        self.assertIn("actions/deploy-pages@v4", workflow)


if __name__ == "__main__":
    unittest.main()
