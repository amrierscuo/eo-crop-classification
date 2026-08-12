"""Build the publishable UNRUN notebook for research direction 2."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "02_Rwanda_Field_Boundary_UNet_CNN_UNRUN.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        r"""
        # Direction 2 — Rwanda field-boundary segmentation with U-Net and CNN encoders

        **Executable research notebook · frozen spatial split · public-data workflow**

        This notebook tests whether Rwanda-specific boundary refinement improves a transferable
        field-segmentation model, and whether using two Sentinel-2 dates improves over one date.
        It is designed to produce the geometry-quality conditions consumed later by Direction 1
        (crop classification).

        The study combines:

        - the standardized **Fields of the World (FTW) Rwanda** release: 70 chips, split into
          57 train / 6 validation / 7 test;
        - the released **CC-BY FTW three-class U-Net / EfficientNet-B3** checkpoint as a
          transferable background/field/boundary teacher;
        - two Rwanda-specific binary boundary U-Nets with ResNet-18 CNN encoders:
          one Sentinel-2 date versus two dates;
        - probability fusion, tolerance-aware boundary metrics, object-core matching,
          tile-bootstrap uncertainty, GeoTIFF and GeoJSON exports.

        ## Execution contract

        - `full` is the default and is the only profile used for scientific conclusions.
        - `smoke` runs two epochs and is diagnostic only.
        - Set `CROP_DIRECTION2_FORCE_RERUN=1` to retrain instead of reusing validated checkpoints.
        - Public downloads occur only when `CROP_DIRECTION2_ALLOW_DOWNLOAD=1` is set.
        - Planet NICFI imagery is **not redistributed** and is not silently downloaded.
        - All metrics exclude FTW class 3 (`unlabelled / ignore`).

        Official sources: [NASA/Radiant Rwanda dataset](https://source.coop/nasa/rwanda-field-boundary-competition),
        [FTW Rwanda](https://source.coop/kerner-lab/fields-of-the-world-rwanda),
        [FTW baselines](https://github.com/fieldsoftheworld/ftw-baselines), and
        [FTW paper](https://arxiv.org/abs/2409.16252).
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

        import geopandas as gpd
        import numpy as np
        import pandas as pd
        import rasterio
        import torch
        from IPython.display import Image, Markdown, SVG, display

        RUN_PROFILE = os.environ.get("CROP_DIRECTION2_PROFILE", "full").strip().lower()
        if RUN_PROFILE not in {"full", "smoke"}:
            raise ValueError("CROP_DIRECTION2_PROFILE must be 'full' or 'smoke'.")
        FORCE_RERUN = os.environ.get("CROP_DIRECTION2_FORCE_RERUN", "0").strip().lower() in {
            "1", "true", "yes"
        }
        ALLOW_DOWNLOAD = os.environ.get("CROP_DIRECTION2_ALLOW_DOWNLOAD", "0").strip().lower() in {
            "1", "true", "yes"
        }

        def locate_project_root(start: Path) -> Path:
            for candidate in [start.resolve(), *start.resolve().parents]:
                if (candidate / "configs/direction2_rwanda_hybrid.json").is_file():
                    return candidate
            raise FileNotFoundError("Could not locate crop_recovered_project root.")

        PROJECT_ROOT = locate_project_root(Path.cwd())
        WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
        DIRECTION2_PYTHON = Path(sys.executable).resolve()
        OUTPUT_ROOT = PROJECT_ROOT / "notebook_outputs/02_direction"
        PROFILE_ROOT = OUTPUT_ROOT / RUN_PROFILE
        FIGURE_ROOT = OUTPUT_ROOT / "figures" / RUN_PROFILE
        DATA_ROOT = PROJECT_ROOT / "data/direction2/ftw/rwanda"
        MODEL_PATH = PROJECT_ROOT / "models/direction2/3_Class_CCBY_FTW_Pretrained.ckpt"
        CONFIG_PATH = PROJECT_ROOT / "configs/direction2_rwanda_hybrid.json"
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

        def run_command(command: list[str], timeout: int = 3600) -> str:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=True,
            )
            output = "\n".join(part for part in [completed.stdout.strip(), completed.stderr.strip()] if part)
            return output

        print(f"profile={RUN_PROFILE}")
        print(f"force_rerun={FORCE_RERUN}")
        print(f"allow_download={ALLOW_DOWNLOAD}")
        print(f"project={PROJECT_ROOT}")
        print(f"python={DIRECTION2_PYTHON}")
        """
    ),
    md(
        r"""
        ## 1. Runtime and reproducibility guard

        The full profile requires CUDA. Deterministic seeds, the exact FTW archive checksum,
        the checkpoint SHA-256, the configuration hash, and every source-raster hash are
        recorded. A failed guard stops execution.
        """
    ),
    code(
        r"""
        runtime = {
            "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
            "platform": platform.platform(),
            "python": sys.version.replace("\n", " "),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "geopandas": gpd.__version__,
            "rasterio": rasterio.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "profile": RUN_PROFILE,
        }
        if not runtime["cuda_available"]:
            raise RuntimeError("CUDA is required for Direction 2.")
        display(pd.Series(runtime, name="value").to_frame())
        """
    ),
    md(
        r"""
        ## 2. Data and model acquisition

        FTW Rwanda is CC-BY-4.0 and can be downloaded reproducibly. The released FTW model is
        a CC-BY-trained checkpoint from the official baseline repository. Raw Planet NICFI
        imagery has a separate participant licence; the configuration keeps that branch off
        and forbids redistribution.
        """
    ),
    code(
        r"""
        data_manifest = PROJECT_ROOT / "data/direction2/FTW_RWANDA_DATA_MANIFEST.json"
        if not data_manifest.is_file():
            if not ALLOW_DOWNLOAD:
                raise FileNotFoundError(
                    "FTW Rwanda is missing. Set CROP_DIRECTION2_ALLOW_DOWNLOAD=1 or run "
                    "python src/download_direction2_data.py"
                )
            print(run_command([str(DIRECTION2_PYTHON), "src/download_direction2_data.py"], timeout=1800))
        if not MODEL_PATH.is_file():
            if not ALLOW_DOWNLOAD:
                raise FileNotFoundError(
                    "FTW checkpoint is missing. Set CROP_DIRECTION2_ALLOW_DOWNLOAD=1 or run "
                    "python src/download_direction2_checkpoint.py"
                )
            print(run_command([str(DIRECTION2_PYTHON), "src/download_direction2_checkpoint.py"], timeout=1800))

        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        manifest = json.loads(data_manifest.read_text(encoding="utf-8"))
        policy = {
            "FTW licence": config["data"]["ftw_licence"],
            "FTW archive MD5": manifest["archive_md5"],
            "Planet branch enabled": config["data"]["planet_nicfi"]["enabled"],
            "Planet licence accepted": config["data"]["planet_nicfi"]["participant_licence_accepted"],
            "Redistribute raw Planet": config["data"]["planet_nicfi"]["redistribute_raw_imagery"],
            "Checkpoint SHA-256": config["experiments"][0]["checkpoint_sha256"],
        }
        display(pd.Series(policy, name="value").to_frame())
        assert policy["Redistribute raw Planet"] is False
        """
    ),
    md(
        r"""
        ## 3. Frozen data audit and the presence-only constraint

        Rwanda is not an exhaustive three-class training set. Pixels outside the selected,
        fully-contained reference fields are class 3 (`ignore`), not background. A Rwanda-only
        three-class U-Net would therefore have no supervised background examples and is rejected
        by design. The valid alternative is:

        1. learn **boundary versus non-boundary** only on labelled pixels;
        2. obtain field/background support from the transferable FTW teacher;
        3. fuse both probabilities for semantic and instance outputs.
        """
    ),
    code(
        r"""
        print(run_command([str(DIRECTION2_PYTHON), "src/audit_direction2_data.py"], timeout=900))
        audit = json.loads((OUTPUT_ROOT / "audit/DATA_AUDIT.json").read_text(encoding="utf-8"))
        class_balance = pd.read_csv(OUTPUT_ROOT / "audit/class_balance.csv")
        split_registry = pd.read_csv(OUTPUT_ROOT / "audit/split_registry.csv")
        display(class_balance.style.format({"fraction_all_pixels": "{:.3%}"}))
        display(split_registry.groupby("split").size().rename("chips").to_frame())
        display(pd.Series({
            "valid_fraction": audit["valid_fraction"],
            "ignore_fraction": 1 - audit["valid_fraction"],
            "background_pixels": int(class_balance.loc[class_balance.class_id == 0, "pixels"].iloc[0]),
            "south_up_tiles": audit["south_up_tiles"],
            "labelled_instance_sum_by_tile": audit["labelled_instances_sum_by_tile"],
        }, name="value").to_frame())
        assert int(class_balance.loc[class_balance.class_id == 0, "pixels"].iloc[0]) == 0
        assert audit["split_counts"] == {"train": 57, "test": 7, "val": 6}
        display(Image(filename=str(OUTPUT_ROOT / "audit/input_montage.png"), width=1100))
        display(Image(filename=str(OUTPUT_ROOT / "audit/split_map.png"), width=720))
        """
    ),
    md(
        r"""
        ## 4. Model design

        ```text
        two-date RGB+NIR ──> released FTW U-Net / EfficientNet-B3 ──> p(background)
                                    │
        one- or two-date RGB+NIR ──> Rwanda U-Net / ResNet-18 ──────> p(boundary)
                                    │
                                    └─ calibrated fusion
                                       p0 = teacher background
                                       p2 = (1-p0) × refiner boundary
                                       p1 = (1-p0) × (1-refiner boundary)
        ```

        The threshold is selected on the six validation tiles. The seven test tiles are used
        once for final metrics. Boundary F1 is reported exactly and with 1/2-pixel tolerance;
        thin boundaries make the tolerance-aware scores essential. Object matching uses only
        labelled field interiors and IoU ≥ 0.5.
        """
    ),
    code(
        r"""
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        teacher_metadata = checkpoint["hyper_parameters"]
        teacher_parameters = sum(value.numel() for key, value in checkpoint["state_dict"].items() if key.startswith("model."))
        experiment_table = pd.DataFrame(config["experiments"])
        display(pd.Series({
            "architecture": teacher_metadata["model"],
            "CNN encoder": teacher_metadata["backbone"],
            "input channels": teacher_metadata["in_channels"],
            "output classes": teacher_metadata["num_classes"],
            "parameters": teacher_parameters,
            "ignore index": teacher_metadata["ignore_index"],
        }, name="teacher").to_frame())
        display(experiment_table.fillna("—"))
        del checkpoint
        """
    ),
    md(
        r"""
        ## 5. Unit tests before fitting

        Tests cover the frozen split, channel contract, ignored-pixel loss, HTTP range assembly,
        threshold calibration, tolerance-aware boundary matching, and object-core matching.
        """
    ),
    code(
        r"""
        test_output = run_command(
            [str(DIRECTION2_PYTHON), "-m", "unittest", "discover", "-s", "tests", "-p", "test_direction2.py", "-v"],
            timeout=600,
        )
        print(test_output)
        """
    ),
    md(
        r"""
        ## 6. Train, evaluate, and export

        Checkpoints are written under the selected profile. Re-execution reuses them unless
        `CROP_DIRECTION2_FORCE_RERUN=1` is set. `smoke` outputs are never mixed with `full`.
        """
    ),
    code(
        r"""
        command = [
            str(DIRECTION2_PYTHON),
            "src/run_direction2_experiment.py",
            "--config", str(CONFIG_PATH),
            "--profile", RUN_PROFILE,
            "--output", str(OUTPUT_ROOT),
        ]
        if FORCE_RERUN:
            command.append("--force")
        execution_output = run_command(command, timeout=7200)
        print("\n".join(execution_output.splitlines()[-40:]))

        render_output = run_command(
            [str(DIRECTION2_PYTHON), "src/render_direction2_results.py", "--profile", RUN_PROFILE],
            timeout=900,
        )
        print(render_output)
        """
    ),
    md(
        r"""
        ## 7. Test results

        Intervals are percentile bootstrap intervals with the tile as the resampling unit.
        With only seven test tiles, they describe uncertainty across these tiles and must not
        be presented as national confidence intervals.
        """
    ),
    code(
        r"""
        summary = pd.read_csv(PROFILE_ROOT / "test_metrics_summary.csv")
        columns = [
            "experiment_id",
            "boundary_f1_tol0_mean",
            "boundary_f1_tol1_mean",
            "boundary_f1_tol1_ci_low",
            "boundary_f1_tol1_ci_high",
            "boundary_f1_tol2_mean",
            "object_f1_mean",
            "object_f1_ci_low",
            "object_f1_ci_high",
            "count_error_mean",
        ]
        display(summary[columns].style.format({column: "{:.3f}" for column in columns if column != "experiment_id"}))

        indexed = summary.set_index("experiment_id")
        teacher = indexed.loc["official_ftw_ccby_zero_shot"]
        one_date = indexed.loc["fused_teacher_plus_rwanda_boundary_single_date"]
        two_date = indexed.loc["fused_teacher_plus_rwanda_boundary_two_date"]
        interpretation = f'''
        **Profile: `{RUN_PROFILE}`.**

        - FTW teacher boundary F1@1: **{teacher.boundary_f1_tol1_mean:.3f}**.
        - Teacher + one-date Rwanda refiner: **{one_date.boundary_f1_tol1_mean:.3f}**
          (Δ = {one_date.boundary_f1_tol1_mean - teacher.boundary_f1_tol1_mean:+.3f}).
        - Teacher + two-date Rwanda refiner: **{two_date.boundary_f1_tol1_mean:.3f}**
          (Δ = {two_date.boundary_f1_tol1_mean - teacher.boundary_f1_tol1_mean:+.3f}).
        - Object-core F1 changes from **{teacher.object_f1_mean:.3f}** to
          **{one_date.object_f1_mean:.3f}** (one date) and **{two_date.object_f1_mean:.3f}**
          (two dates).

        These are paired conditions on the same frozen test tiles. The bootstrap intervals are
        wide and overlapping, so temporal superiority is not claimed from seven tiles.
        '''
        display(Markdown(interpretation))
        """
    ),
    code(
        r"""
        histories = []
        for experiment_id in ["rwanda_boundary_single_date", "rwanda_boundary_two_date"]:
            history = pd.read_csv(PROFILE_ROOT / experiment_id / "training_history.csv")
            best = history.loc[history["val_boundary_f1_tol1"].idxmax()].copy()
            best["experiment_id"] = experiment_id
            histories.append(best)
        display(pd.DataFrame(histories).set_index("experiment_id").style.format(precision=4))
        display(SVG(filename=str(FIGURE_ROOT / "boundary_f1_comparison.svg")))
        """
    ),
    md(
        r"""
        ## 8. Qualitative evaluation on the labelled support

        Gray pixels are outside the evaluation support. Complete, unmasked predictions are
        still exported for downstream use, but no accuracy claim is made there.
        """
    ),
    code(
        r"""
        for experiment_id in [
            "official_ftw_ccby_zero_shot",
            "fused_teacher_plus_rwanda_boundary_single_date",
            "fused_teacher_plus_rwanda_boundary_two_date",
        ]:
            display(Markdown(f"### {experiment_id}"))
            display(Image(filename=str(FIGURE_ROOT / f"{experiment_id}_montage.png"), width=1150))
        """
    ),
    md(
        r"""
        ## 9. Direction-1 input contract

        Each of the three geometry-quality conditions exports, per test tile:

        - a three-band probability GeoTIFF (`background`, `interior`, `boundary`);
        - a semantic GeoTIFF;
        - an instance-core GeoTIFF;
        - GeoJSON polygons preserving the released EPSG:4326 transform.

        Direction 1 will compare crop classification under reference parcels and these predicted
        parcel conditions, while Direction 3 supplies the independent CRS/resampling conditions.
        """
    ),
    code(
        r"""
        contract_path = PROFILE_ROOT / "DIRECTION1_INPUT_CONTRACT.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        condition_records = []
        for condition in contract["conditions"]:
            directory = Path(condition["prediction_directory"])
            condition_records.append({
                "condition": condition["id"],
                "files": len(list(directory.glob("*"))),
                "GeoTIFFs": len(list(directory.glob("*.tif"))),
                "GeoJSONs": len(list(directory.glob("*.geojson"))),
                "boundary_F1@1": condition["metrics"]["boundary_f1_tol1_mean"],
                "object_F1": condition["metrics"]["object_f1_mean"],
            })
        display(pd.DataFrame(condition_records).style.format({"boundary_F1@1": "{:.3f}", "object_F1": "{:.3f}"}))
        display(Markdown(f"Contract: `{contract_path.relative_to(PROJECT_ROOT)}`"))
        """
    ),
    md(
        r"""
        ## 10. Interpretation and limits

        1. **Rwanda-specific refinement is useful.** In the full run it improves boundary
           precision, exact/tolerant F1, object-core F1, and count bias relative to the released
           teacher on the labelled test support.
        2. **More dates are not uniformly better.** One date gives the stronger boundary score;
           two dates give the slightly stronger object-core score. Their tile-bootstrap intervals
           overlap, so this is a metric-dependent observation, not a universal ranking.
        3. **Presence-only labels constrain every claim.** Roughly three quarters of pixels are
           ignored and there are no supervised background pixels in Rwanda. Unmasked national
           mapping quality is therefore not identified by this experiment.
        4. **The instance output is a core segmentation.** A downstream polygonization/calibration
           stage remains part of Direction 1, where the effect on crop classification can be
           measured directly.
        5. **Planet remains an opt-in extension.** Its six-date, higher-resolution imagery is
           scientifically valuable, but raw files cannot be bundled into the public repository.

        The decisive next question is not merely which segmenter has the best boundary F1, but
        which geometric error modes materially change parcel-level crop classification.
        """
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3 (Direction 2)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "direction": 2,
        "default_profile": "full",
    },
)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
