"""Build the single publishable Direction 1 source notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "01_Integrated_Crop_Classification_UNRUN.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        r"""
        # Direction 1 — geometry, grid and multi-view crop classification

        **Single reproducible notebook · PASTIS-R · fixed-oracle evaluation · paper-ready result**

        Research question: **how much do parcel-boundary quality, raster grid/resampling and
        Sentinel-1/Sentinel-2 representation affect crop classification?**

        This notebook connects the completed segmentation and CRS directions to parcel-level crop
        classification. It reports the frozen common-support experiment:

        - reference geometry plus three Rwanda-calibrated empirical proxy geometries;
        - native, Lambert-93 nearest and Lambert-93 bilinear grid conditions;
        - S2-only, S1-only, early/input fusion and dual-encoder feature fusion;
        - official, 1 km and group-aware 5 km five-fold regimes;
        - a strong Random Forest screen and a primary TempCNN model;
        - paired 2,000-repetition cluster bootstrap intervals.

        The default execution is network-free and reads verified artifacts. Set
        `CROP_DIRECTION1_RUN_LONG=1` to rerun the checkpointed computational stages; downloading
        the official 53.7 GB PASTIS-R archive additionally requires
        `CROP_DIRECTION1_ALLOW_DOWNLOAD=1`.

        Official project sources: [PASTIS benchmark](https://github.com/VSainteuf/pastis-benchmark),
        [PASTIS-R archive](https://zenodo.org/records/5735646),
        [TorchGeo PASTIS loader](https://docs.torchgeo.org/en/stable/_modules/torchgeo/datasets/pastis.html)
        and [CropHarvest](https://github.com/nasaharvest/cropharvest).
        """
    ),
    code(
        r"""
        from __future__ import annotations

        import hashlib
        import json
        import os
        import platform
        import subprocess
        import sys
        from pathlib import Path

        import pandas as pd
        import torch
        from IPython.display import Image, Markdown, display

        RUN_LONG = os.environ.get("CROP_DIRECTION1_RUN_LONG", "0") == "1"
        ALLOW_DOWNLOAD = os.environ.get("CROP_DIRECTION1_ALLOW_DOWNLOAD", "0") == "1"

        def locate_project_root(start: Path) -> Path:
            for candidate in [start.resolve(), *start.resolve().parents]:
                if (candidate / "configs/direction1_results_stage_v4.json").is_file():
                    return candidate
            raise FileNotFoundError("Could not locate crop_recovered_project root")

        def sha256_file(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()

        PROJECT_ROOT = locate_project_root(Path.cwd())
        PYTHON = Path(sys.executable).resolve()
        RESULTS_CONFIG = PROJECT_ROOT / "configs/direction1_results_stage_v4.json"
        DIRECTION_ROOT = PROJECT_ROOT / "notebook_outputs/01_direction"
        PAPER_ROOT = DIRECTION_ROOT / "paper_tables"

        runtime = pd.Series(
            {
                "project": str(PROJECT_ROOT),
                "python": sys.version.replace("\n", " "),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "CUDA available": torch.cuda.is_available(),
                "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "run long stages": RUN_LONG,
                "allow official archive download": ALLOW_DOWNLOAD,
            },
            name="value",
        )
        display(runtime.to_frame())
        """
    ),
    md(
        r"""
        ## 1. Reproducibility guard

        Every input contract below was frozen before the corresponding result-table build. A byte
        change in geometry, support, feature matrix, RF, TempCNN or bootstrap artifacts stops the
        notebook. The paper-table audit must also be verified.
        """
    ),
    code(
        r"""
        results_config = json.loads(RESULTS_CONFIG.read_text(encoding="utf-8"))
        contract_rows = []
        for contract in results_config["contracts"]:
            path = PROJECT_ROOT / contract["path"]
            actual = sha256_file(path) if path.is_file() else None
            contract_rows.append(
                {
                    "id": contract["id"],
                    "path": contract["path"],
                    "exists": path.is_file(),
                    "SHA-256 matches": actual == contract["sha256"],
                }
            )
        contract_table = pd.DataFrame(contract_rows)
        display(contract_table)
        assert contract_table["exists"].all()
        assert contract_table["SHA-256 matches"].all()

        paper_audit = json.loads((PAPER_ROOT / "PAPER_TABLES_AUDIT.json").read_text(encoding="utf-8"))
        paper_manifest = json.loads((PAPER_ROOT / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
        assert paper_audit["status"] == "verified"
        assert paper_audit["all_source_audits_verified"]
        assert paper_manifest["status"] == "completed"
        display(pd.Series(paper_audit, name="paper-table audit").to_frame())
        """
    ),
    md(
        r"""
        ## 2. Frozen study population and factorial design

        The analysis uses the intersection of parcels matched under all four geometry conditions.
        This guarantees paired evaluation but makes the estimand conditional on survivable common
        support. Crop labels were never used to calibrate the Rwanda-derived proxy geometries.
        """
    ),
    code(
        r"""
        design = pd.read_csv(PAPER_ROOT / "TABLE_01_STUDY_DESIGN.csv")
        primary_config = json.loads(
            (PROJECT_ROOT / "configs/direction1_tempcnn_primary_v1.json").read_text(encoding="utf-8")
        )
        display(design)
        display(
            pd.DataFrame(
                {
                    "split regime": [value["id"] for value in primary_config["split_regimes"]],
                    "fold column": [value["fold_column"] for value in primary_config["split_regimes"]],
                }
            )
        )
        display(pd.Series({
            "geometries": primary_config["evaluation_geometries"],
            "grids": primary_config["grid_conditions"],
            "views": list(primary_config["views"]),
            "training geometry": primary_config["training_geometry"],
        }, name="frozen value").to_frame())
        """
    ),
    md(
        r"""
        ## 3. Full reproduction path (checkpointed, disabled by default)

        The table lists the complete stage order. Every expensive stage writes atomic per-task or
        per-patch checkpoints. A rerun validates existing hashes and resumes rather than starting
        over. The archive download is deliberately separate from `RUN_LONG`.
        """
    ),
    code(
        r"""
        stages = [
            ("audit official PASTIS-R", "src/audit_direction1_pastis_r.py"),
            ("full empirical geometry", "src/run_direction1_full_geometry.py"),
            ("grid/block registry", "src/build_direction1_grid_block_registry.py"),
            ("spatial folds", "src/build_direction1_spatial_folds.py"),
            ("grid roundtrip audit", "src/audit_direction1_grid_roundtrip.py"),
            ("common classification support", "src/build_direction1_classification_support.py"),
            ("feature-extraction smoke", "src/audit_direction1_feature_extraction.py"),
            ("full monthly features", "src/extract_direction1_full_features.py"),
            ("dense model matrix", "src/consolidate_direction1_features.py"),
            ("Random Forest screen", "src/run_direction1_rf_screen.py"),
            ("RF paired bootstrap", "src/bootstrap_direction1_rf_screen.py"),
            ("TempCNN deterministic smoke", "src/smoke_direction1_tempcnn.py"),
            ("TempCNN primary", "src/run_direction1_tempcnn_primary.py"),
            ("TempCNN factor bootstrap", "src/bootstrap_direction1_tempcnn_primary.py"),
            ("TempCNN split bootstrap", "src/bootstrap_direction1_tempcnn_splits.py"),
            ("TempCNN versus RF bootstrap", "src/bootstrap_direction1_tempcnn_vs_rf.py"),
            ("direct Belle-Ile external gate", "src/run_direction1_belle_ile_direct_gate.py"),
            ("paper tables and figures", "src/build_direction1_paper_tables.py"),
        ]
        display(pd.DataFrame(stages, columns=["stage", "script"]))

        if ALLOW_DOWNLOAD:
            subprocess.run(
                [str(PYTHON), "src/download_direction1_pastis_r.py"],
                cwd=PROJECT_ROOT,
                check=True,
            )
        if RUN_LONG:
            if not torch.cuda.is_available():
                raise RuntimeError("The frozen TempCNN primary path requires CUDA")
            for stage, script in stages:
                print(f"\n=== {stage} ===", flush=True)
                subprocess.run([str(PYTHON), script], cwd=PROJECT_ROOT, check=True)
        else:
            print("Long stages not requested; verified frozen artifacts are used below.")
        """
    ),
    md(
        r"""
        ## 4. Geometry, grids and common feature matrix

        The official archive audit covers all 2,433 metadata patches. The classifier population
        contains 13,042 parcels from 2,368 patches, with exactly 12 feature cells per parcel
        (four geometries × three grids), 16 calendar months and 16 S1/S2 channels.

        The three non-oracle conditions remain explicitly labelled **empirical Rwanda-calibrated
        proxies**. They are not direct neural predictions on PASTIS-R.
        """
    ),
    code(
        r"""
        geometry_decision = json.loads(
            (DIRECTION_ROOT / "full_geometry/FULL_GEOMETRY_DECISION.json").read_text(encoding="utf-8")
        )
        support_audit = json.loads(
            (DIRECTION_ROOT / "classification_support/CLASSIFICATION_SUPPORT_AUDIT.json").read_text(encoding="utf-8")
        )
        matrix_audit = json.loads(
            (DIRECTION_ROOT / "model_matrix/MODEL_MATRIX_AUDIT.json").read_text(encoding="utf-8")
        )
        assert geometry_decision["status"] == "full_geometry_complete"
        assert support_audit["status"] == "verified"
        assert matrix_audit["status"] == "verified"
        display(pd.Series(geometry_decision, name="full geometry").to_frame())
        display(pd.Series({
            "samples": matrix_audit["samples"],
            "feature shape": matrix_audit["features_shape"],
            "presence shape": matrix_audit["presence_shape"],
            "expected cells/sample": matrix_audit["pairing"]["expected_cells_per_sample"],
            "all factor cells filled": matrix_audit["all_factor_cells_filled"],
            "all feature values finite": matrix_audit["all_features_finite"],
        }, name="model matrix").to_frame())
        """
    ),
    md(
        r"""
        ## 5. Fixed-oracle TempCNN primary experiment

        For outer test fold `k`, fold `(k mod 5)+1` is validation and the other three folds are
        training. Normalization uses present months from training-oracle samples only; missing
        months remain zero and explicit sensor-presence channels are appended. One fitted model is
        evaluated unchanged on all four parcel geometries.

        Feature fusion uses separate S2 and S1 temporal encoders. Early/input fusion concatenates
        all sensor channels before one encoder. The 180 saved model files also contain the fitted
        normalizers and frozen view definition for downstream tooling.
        """
    ),
    code(
        r"""
        temp_audit = json.loads(
            (DIRECTION_ROOT / "tempcnn_primary/TEMPCNN_PRIMARY_AUDIT.json").read_text(encoding="utf-8")
        )
        temp_decision = json.loads(
            (DIRECTION_ROOT / "tempcnn_primary/TEMPCNN_PRIMARY_DECISION.json").read_text(encoding="utf-8")
        )
        model_index = pd.read_csv(DIRECTION_ROOT / "tempcnn_primary/TEMPCNN_MODEL_INDEX.csv")
        assert temp_audit["status"] == "verified"
        assert temp_decision["status"] == "tempcnn_primary_complete"
        display(pd.Series(temp_audit, name="primary audit").to_frame())
        display(
            model_index.groupby(["split_regime", "view"], as_index=False).agg(
                fits=("task_key", "size"),
                median_best_epoch=("best_epoch", "median"),
                median_validation_macro_f1=("best_validation_macro_f1", "median"),
                training_seconds=("training_seconds", "sum"),
            )
        )
        """
    ),
    md(
        r"""
        ## 6. Main boundary-quality result

        Negative values mean that the empirical proxy geometry lowers crop macro-F1 relative to
        the oracle parcel, using the same fitted classifier. This is the cleanest contrast in the
        factorial experiment because model weights and the test cohort are held fixed.
        """
    ),
    code(
        r"""
        geometry_table = pd.read_csv(
            PAPER_ROOT / "TABLE_04_GEOMETRY_EFFECTS_5KM_NATIVE_FUSION.csv"
        )
        display(geometry_table)
        display(Image(filename=str(PAPER_ROOT / "FIGURE_01_GEOMETRY_EFFECTS_5KM_NATIVE.png"), width=1050))

        paper_summary = json.loads(
            (PAPER_ROOT / "DIRECTION1_PAPER_SUMMARY.json").read_text(encoding="utf-8")
        )
        display(pd.Series(paper_summary["geometry"], name="all factor cells").to_frame())
        """
    ),
    md(
        r"""
        ## 7. S1/S2 and fusion contribution

        Both fusion variants improve over S2-only in all 72 matched comparisons. The dual encoder
        is not uniformly better than the simpler input-fusion encoder: it is lower in 28/36 direct
        comparisons, with 20 conditional IC95% entirely below zero.
        """
    ),
    code(
        r"""
        focus_scores = pd.read_csv(PAPER_ROOT / "TABLE_02_PRIMARY_5KM_NATIVE_SCORES.csv")
        view_effects = pd.read_csv(PAPER_ROOT / "TABLE_06_VIEW_EFFECTS_5KM_NATIVE_ORACLE.csv")
        display(focus_scores.loc[focus_scores["geometry_condition"].eq("oracle_reference_instances")])
        display(view_effects)
        display(Image(filename=str(PAPER_ROOT / "FIGURE_02_VIEW_EFFECTS_5KM_NATIVE_ORACLE.png"), width=1050))
        """
    ),
    md(
        r"""
        ## 8. Official, 1 km and 5 km folds

        The 1 km registry has one patch per common-support block, so it is a fold-assignment
        robustness check rather than a spatial buffer. The 5 km folds are group-aware and have no
        group leakage. Their internal OOF scores do not show a systematic penalty versus official
        folds; this must not be presented as external geographic transfer.
        """
    ),
    code(
        r"""
        split_global = pd.read_csv(PAPER_ROOT / "TABLE_08_SPATIAL_SPLIT_EFFECTS_GLOBAL.csv")
        split_focus = pd.read_csv(PAPER_ROOT / "TABLE_09_SPATIAL_SPLIT_EFFECTS_NATIVE_ORACLE.csv")
        display(split_global)
        display(split_focus[[
            "alternative_split", "view", "point_delta", "ci95_low", "ci95_high", "ci_excludes_zero"
        ]])
        display(Image(filename=str(PAPER_ROOT / "FIGURE_03_SPATIAL_SPLIT_EFFECTS_NATIVE_ORACLE.png"), width=1050))
        """
    ),
    md(
        r"""
        ## 9. Strong RF baseline versus TempCNN

        Model complexity is not assumed to win. The direct paired comparison shows that TempCNN
        improves S2-only, while RF is substantially stronger for S1-only and remains stronger for
        input fusion. The scientific contribution is therefore the controlled propagation of
        geometry error and the multi-view ablation—not a claim that TempCNN is the best classifier.
        """
    ),
    code(
        r"""
        estimator_global = pd.read_csv(PAPER_ROOT / "TABLE_10_ESTIMATOR_EFFECTS_GLOBAL.csv")
        estimator_focus = pd.read_csv(PAPER_ROOT / "TABLE_11_ESTIMATOR_EFFECTS_5KM_NATIVE_ORACLE.csv")
        display(estimator_global)
        display(estimator_focus)
        display(Image(filename=str(PAPER_ROOT / "FIGURE_04_TEMPCNN_VS_RF_5KM_NATIVE_ORACLE.png"), width=1050))
        """
    ),
    md(
        r"""
        ## 10. Per-class diagnostic

        The official semantic IDs are retained as integers; class names are not guessed. The table
        below is the 5 km/native/oracle result and includes common-cohort support per class.
        """
    ),
    code(
        r"""
        class_scores = pd.read_csv(PAPER_ROOT / "TABLE_12_PER_CLASS_F1_5KM_NATIVE_ORACLE.csv")
        class_matrix = class_scores.pivot(index=["crop_class", "samples"], columns="view", values="f1")
        display(class_matrix)
        """
    ),
    md(
        r"""
        ## 11. Inference tool for external parcel time series

        The five-fold ensemble CLI accepts `N × 16 months × 16 channels` parcel feature cubes and
        a binary `N × 16 × 3` sensor-presence tensor. It returns all 18 probabilities plus
        confidence, entropy, fold-vote agreement and ensemble spread. The default ensemble is
        5 km/native/input fusion; each fold applies its own training-only normalizer.

        ```powershell
        python src/predict_direction1_tempcnn.py input_features.npz `
          --output crop_probabilities.csv
        ```

        The tool is for genuinely external parcels. Averaging all five models to rescore PASTIS-R
        would leak benchmark training samples and is explicitly outside its scientific scope.
        """
    ),
    code(
        r"""
        tool_config = json.loads(
            (PROJECT_ROOT / "configs/direction1_inference_tool_v1.json").read_text(encoding="utf-8")
        )
        tool_audit = json.loads(
            (DIRECTION_ROOT / "inference_tool_smoke/SMOKE_AUDIT.json").read_text(encoding="utf-8")
        )
        tool_example = pd.read_csv(
            DIRECTION_ROOT / "inference_tool_smoke/SMOKE_PREDICTIONS_A.csv"
        )
        assert tool_audit["status"] == "verified"
        display(pd.Series(tool_config["default_ensemble"], name="default ensemble").to_frame())
        display(pd.Series(tool_audit, name="inference smoke").to_frame())
        display(tool_example.head(6))
        """
    ),
    md(
        r"""
        ## 12. Direct external check on Belle-Ile

        The three frozen Direction 2 models were also applied directly to the real 2017
        Belle-Ile Sentinel-2 scene. This is a separate zero-shot geographic-transfer check, not a
        substitute for the primary PASTIS-R experiment. Its parcel-support thresholds were fixed
        before inference.

        The check failed: the three conditions matched 22, 19 and 42 of 1,044 eligible parcels,
        and only one parcel was common to all three. Crop classification on that single parcel is
        therefore not authorized. The negative result is retained as evidence that pixel-level
        edge detection does not automatically yield stable registry-aligned field objects in a
        new region.
        """
    ),
    code(
        r"""
        belle_root = DIRECTION_ROOT / "belle_ile_direct_gate"
        belle_manifest = json.loads((belle_root / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
        belle_decision = json.loads((belle_root / "GATE_DECISION.json").read_text(encoding="utf-8"))
        belle_summary = pd.read_csv(belle_root / "CONDITION_SUMMARY.csv")
        assert belle_manifest["status"] == "completed"
        assert belle_decision["status"] == "direct_belle_ile_gate_failed"
        assert belle_decision["common_support"]["classification_parcels"] == 1
        display(belle_summary[[
            "condition",
            "matched_classification_parcels",
            "classification_match_rate",
            "minimum_matches_in_any_fold",
            "object_f1",
            "boundary_f1_tol1",
        ]])
        display(Image(filename=str(belle_root / "gate_summary.png"), width=1050))
        display(Image(filename=str(belle_root / "geometry_examples.png"), width=1200))
        """
    ),
    md(
        r"""
        ## 13. Conclusions and limits

        1. **Boundary quality matters:** 106/108 geometry contrasts are negative; the single-date
           proxy is negative in all 36 cells and significantly negative in 35.
        2. **Fusion matters more than encoder complexity:** both S1+S2 variants beat S2-only in all
           comparisons, but the dual encoder has no general advantage over input fusion.
        3. **Grid effects are small on average but not treated as pure causal effects:** grid and
           view cells are independently fitted and their conditional intervals include training
           stochasticity. Geometry effects reuse the same model and are the stronger inference.
        4. **No spatial-CV collapse is observed at 5 km**, but this remains internal grouped CV.
        5. **RF is a necessary baseline:** TempCNN wins optical-only; RF wins radar-only and fusion.
        6. **Direct transfer to Belle-Ile is not supported:** only one crop-labelled parcel is
           matched by all three segmentation conditions, so no direct external crop score is
           reported.

        Bootstrap intervals resample patches/blocks and are conditional on the frozen OOF model
        ensembles. They do not include between-seed retraining variance. Results describe the
        common matched-parcel cohort, not all PASTIS-R parcels.
        """
    ),
    code(
        r"""
        results_markdown = (PAPER_ROOT / "DIRECTION1_PAPER_RESULTS.md").read_text(encoding="utf-8")
        display(Markdown(results_markdown))

        artifact_rows = []
        for artifact in paper_manifest["artifacts"]:
            artifact_rows.append({
                "path": artifact["path"],
                "bytes": artifact["bytes"],
                "SHA-256": artifact["sha256"],
            })
        display(pd.DataFrame(artifact_rows))
        """
    ),
]

for index, cell in enumerate(cells):
    cell["id"] = f"direction1-final-{index:02d}"

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3 (Direction 1)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "direction1": {
            "stage": "paper-ready fixed-oracle primary",
            "source": "build_direction1_notebook.py",
            "long_run_default": False,
        },
    },
)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
