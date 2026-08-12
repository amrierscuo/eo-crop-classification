"""Build the publishable UNRUN notebook for research direction 3."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "03_CRS_Reprojection_Crop_Classification_UNRUN.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        r"""
        # Direction 3 — CRS, resampling and parcel-level crop classification

        **Executable paper notebook · public-data workflow · frozen spatial splits**

        This notebook reproduces the completed third research direction. It quantifies how
        target CRS and raster-resampling choices change parcel-level Sentinel-2 features and
        crop-classification scores. It covers:

        - Belle-Île v2: 12 dates × 4 bands, block sensitivity at 1/2/5 km;
        - Belle-Île v3: 12 dates × 10 bands, frozen split registries;
        - FRH04 mainland: external 10-band spatial replication;
        - exact native-grid identity controls, paired deltas and bootstrap intervals;
        - paper-ready tables, deterministic figures and web-export contracts.

        Direction 3 is intentionally completed before direction 2 (field-boundary
        segmentation) and direction 1 (combined impact on crop classification). Its outputs
        become immutable inputs to those later notebooks.

        ## Execution contract

        - `full` (default): compute features and all spatial CV reports into an isolated
          notebook output directory; completed checkpoints are validated and reused on resume.
        - Set `CROP_DIRECTION3_FORCE_RERUN=1` to rebuild every full-profile checkpoint.
        - `verify`: validate and visualize the canonical archived reports without model fitting.
        - No network access is needed after the public inputs have been archived.
        - Canonical outputs are never overwritten.
        """
    ),
    code(
        r"""
        from __future__ import annotations

        import hashlib
        import json
        import os
        import platform
        import shutil
        import subprocess
        import sys
        import time
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go
        from IPython.display import Image, Markdown, display

        RUN_PROFILE = os.environ.get("CROP_DIRECTION3_PROFILE", "full").strip().lower()
        if RUN_PROFILE not in {"full", "verify"}:
            raise ValueError("CROP_DIRECTION3_PROFILE must be 'full' or 'verify'.")
        FORCE_RERUN = os.environ.get("CROP_DIRECTION3_FORCE_RERUN", "0").strip().lower() in {
            "1", "true", "yes"
        }

        def locate_project_root(start: Path) -> Path:
            candidates = [start.resolve(), *start.resolve().parents]
            for candidate in candidates:
                if (candidate / "configs/lane_b_v3_protocol.json").is_file():
                    return candidate
            raise FileNotFoundError("Could not locate crop_recovered_project root.")

        PROJECT_ROOT = locate_project_root(Path.cwd())
        WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
        GEO_PYTHON = WORKSPACE_ROOT / "work/lane_b_geo_env/python.exe"
        if not GEO_PYTHON.is_file():
            raise FileNotFoundError(f"Geospatial Python runtime missing: {GEO_PYTHON}")

        NOTEBOOK_OUTPUT = PROJECT_ROOT / "notebook_outputs/03_direction"
        FULL_RUN_ROOT = NOTEBOOK_OUTPUT / "full_run"
        ARTIFACT_ROOT = NOTEBOOK_OUTPUT / "artifacts"
        FIGURE_ROOT = NOTEBOOK_OUTPUT / "figures"
        TABLE_ROOT = NOTEBOOK_OUTPUT / "tables"
        INTERACTIVE_ROOT = NOTEBOOK_OUTPUT / "interactive"
        REPORT_ROOT = NOTEBOOK_OUTPUT / "reports"
        for directory in (FULL_RUN_ROOT, ARTIFACT_ROOT, FIGURE_ROOT, TABLE_ROOT, INTERACTIVE_ROOT, REPORT_ROOT):
            directory.mkdir(parents=True, exist_ok=True)

        CONDITION_LABELS = {
            "utm30_nearest": "UTM30 nearest",
            "utm30_bilinear": "UTM30 bilinear",
            "lambert93_nearest": "Lambert-93 nearest",
            "lambert93_bilinear": "Lambert-93 bilinear",
        }
        CONDITION_ORDER = list(CONDITION_LABELS)
        COLORS = {
            "utm30_nearest": "#1565C0",
            "utm30_bilinear": "#64B5F6",
            "lambert93_nearest": "#EF6C00",
            "lambert93_bilinear": "#FFB74D",
        }
        print(f"profile={RUN_PROFILE}")
        print(f"force_rerun={FORCE_RERUN}")
        print(f"project={PROJECT_ROOT}")
        print(f"geo_python={GEO_PYTHON}")
        """
    ),
    md(
        r"""
        ## 1. Environment and scientific contract

        The classifier, parcel order, class filter, seeds and spatial folds are fixed across
        raster conditions. The reported effect is always `alternative − UTM30 nearest`.
        Missing-value imputation is fitted on the training fold only.
        """
    ),
    code(
        r"""
        def command_output(command: list[str], cwd: Path = PROJECT_ROOT) -> str:
            result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=True)
            return result.stdout.strip()

        environment = {
            "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
            "platform": platform.platform(),
            "notebook_python": sys.version.replace("\n", " "),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": plt.matplotlib.__version__,
            "run_profile": RUN_PROFILE,
            "force_rerun": FORCE_RERUN,
            "geo_python": str(GEO_PYTHON),
        }
        environment["geo_runtime"] = command_output(
            [str(GEO_PYTHON), "-c", "import sys, geopandas, rasterio, sklearn; "
             "print(sys.version.split()[0], geopandas.__version__, rasterio.__version__, sklearn.__version__)"]
        )
        try:
            environment["git_commit"] = command_output(["git", "rev-parse", "HEAD"])
        except Exception:
            environment["git_commit"] = None
        display(pd.Series(environment, name="value").to_frame())

        contract = pd.DataFrame(
            [
                ("Reference", "EPSG:32630", "nearest", "10 m", "origin (0,0)"),
                ("Native identity", "EPSG:32630", "bilinear", "10 m", "origin (0,0)"),
                ("CRS effect", "EPSG:2154", "nearest", "10 m", "origin (0,0)"),
                ("CRS + kernel", "EPSG:2154", "bilinear", "10 m", "origin (0,0)"),
            ],
            columns=["role", "target_crs", "kernel", "resolution", "grid_anchor"],
        )
        display(contract)
        """
    ),
    md(
        r"""
        ## 2. Public-source integrity audit

        Raster and official-source hashes are recalculated before any modelling. A failed hash
        is a hard error, not a warning.
        """
    ),
    code(
        r"""
        def sha256(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()

        def verify_manifest(path: Path) -> list[dict]:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            records = []
            if "items" in manifest:
                iterable = [(item["raster"], item["bytes"], item["sha256"]) for item in manifest["items"]]
            elif "files" in manifest:
                iterable = [(item["file"], item["bytes"], item["sha256"]) for item in manifest["files"]]
            else:
                raise ValueError(f"Unsupported source manifest schema: {path}")
            for relative, expected_bytes, expected_hash in iterable:
                candidate = path.parent / relative
                record = {
                    "manifest": str(path.relative_to(PROJECT_ROOT)),
                    "file": relative,
                    "bytes": candidate.stat().st_size if candidate.is_file() else None,
                    "expected_bytes": expected_bytes,
                    "sha256_ok": candidate.is_file() and sha256(candidate).lower() == expected_hash.lower(),
                }
                record["size_ok"] = record["bytes"] == expected_bytes
                if not record["sha256_ok"] or not record["size_ok"]:
                    raise RuntimeError(f"Source integrity failure: {candidate}")
                records.append(record)
            return records

        source_manifests = [
            PROJECT_ROOT / "data/lane_b_v3/source/sentinel2_l2a_extended/SOURCE_MANIFEST.json",
            PROJECT_ROOT / "data/lane_b_external/source/breizhcrops/SOURCE_MANIFEST.json",
            PROJECT_ROOT / "data/lane_b_external/source/sentinel2_l2a_extended/"
            "frh04_mainland_cell_17_453_2017_scl_selected/SOURCE_MANIFEST.json",
        ]
        integrity = pd.DataFrame(
            record for manifest in source_manifests for record in verify_manifest(manifest)
        )
        display(
            integrity.groupby("manifest", as_index=False).agg(
                files=("file", "count"),
                bytes=("bytes", "sum"),
                hashes_ok=("sha256_ok", "sum"),
            )
        )
        print(f"Verified {len(integrity)} public-source files ({integrity['bytes'].sum()/1e6:.1f} MB).")
        """
    ),
    md(
        r"""
        ## 3. Tensor and frozen-split audit

        The aligned UTM nearest/bilinear pair is an identity control. Parcel identifiers must
        agree across all conditions. Frozen registries bind each evaluation to hashes of parcel
        order, labels, geometries and spatial groups.
        """
    ),
    code(
        r"""
        feature_sets = [
            ("Belle-Île v2", PROJECT_ROOT / "outputs/lane_b_v2", (1050, 12, 4)),
            ("Belle-Île v3", PROJECT_ROOT / "outputs/lane_b_v3/extended_bands/features", (1050, 12, 10)),
            ("FRH04 mainland", PROJECT_ROOT / "outputs/lane_b_external/"
             "frh04_mainland_cell_17_453_2017/features", (1183, 12, 10)),
        ]
        tensor_records = []
        for dataset, directory, expected_shape in feature_sets:
            loaded = {}
            ids = {}
            for condition in CONDITION_ORDER:
                path = directory / f"features_{condition}.npz"
                with np.load(path, allow_pickle=False) as archive:
                    loaded[condition] = archive["features"]
                    ids[condition] = archive["ids"]
                if loaded[condition].shape != expected_shape:
                    raise AssertionError((path, loaded[condition].shape, expected_shape))
                tensor_records.append(
                    {
                        "dataset": dataset,
                        "condition": condition,
                        "shape": " × ".join(map(str, loaded[condition].shape)),
                        "finite_fraction": float(np.isfinite(loaded[condition]).mean()),
                    }
                )
            if not all(np.array_equal(ids[CONDITION_ORDER[0]], ids[name]) for name in CONDITION_ORDER[1:]):
                raise AssertionError(f"Parcel IDs are not aligned for {dataset}.")
            if not np.array_equal(loaded["utm30_nearest"], loaded["utm30_bilinear"], equal_nan=True):
                raise AssertionError(f"Native identity control failed for {dataset}.")
        tensor_audit = pd.DataFrame(tensor_records)
        display(tensor_audit)

        registry_sets = [
            ("Belle-Île", PROJECT_ROOT / "data/lane_b_v3/split_registries"),
            ("FRH04 mainland", PROJECT_ROOT / "data/lane_b_external/split_registries/"
             "frh04_mainland_cell_17_453_2017"),
        ]
        registry_records = []
        for dataset, directory in registry_sets:
            for block in (1000, 2000, 5000):
                path = directory / f"spatial_folds_{block}m.json"
                item = json.loads(path.read_text(encoding="utf-8"))
                registry_records.append(
                    {
                        "dataset": dataset,
                        "block_m": block,
                        "groups": item["spatial_group_count"],
                        "folds": item["fold_count"],
                        "seeds": ",".join(map(str, item["seeds"])),
                        "groups_sha256": item["groups_sha256"],
                        "geometry_sha256": item["geometry_sha256"],
                    }
                )
        registry_audit = pd.DataFrame(registry_records)
        display(registry_audit)
        """
    ),
    md(
        r"""
        ## 4. Isolated full rerun

        Full mode writes only below `notebook_outputs/03_direction/full_run`. The source rasters,
        canonical feature tensors, canonical reports and split registries are never modified.
        """
    ),
    code(
        r"""
        CONFIG_ROOT = FULL_RUN_ROOT / "configs"
        CONFIG_ROOT.mkdir(parents=True, exist_ok=True)

        def configured_copy(source: Path, updates: dict, target_name: str) -> Path:
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload.update({key: str(value) if isinstance(value, Path) else value for key, value in updates.items()})
            target = CONFIG_ROOT / target_name
            target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return target

        block_config = configured_copy(
            PROJECT_ROOT / "configs/lane_b_block_sensitivity.json",
            {"output_directory": FULL_RUN_ROOT / "belle_v2_block_sensitivity"},
            "lane_b_block_sensitivity.full.json",
        )
        belle_v3_config = configured_copy(
            PROJECT_ROOT / "configs/lane_b_v3_protocol.json",
            {
                "feature_output_directory": FULL_RUN_ROOT / "belle_v3/features",
                "evaluation_output_directory": FULL_RUN_ROOT / "belle_v3/spatial_cv",
            },
            "lane_b_v3_protocol.full.json",
        )
        external_config = configured_copy(
            PROJECT_ROOT / "configs/lane_b_external_frh04_mainland_protocol.json",
            {
                "feature_output_directory": FULL_RUN_ROOT / "frh04_mainland/features",
                "evaluation_output_directory": FULL_RUN_ROOT / "frh04_mainland/spatial_cv",
            },
            "lane_b_external_protocol.full.json",
        )
        display(pd.DataFrame({"config": [block_config, belle_v3_config, external_config]}))
        """
    ),
    code(
        r"""
        def geo_environment() -> dict[str, str]:
            env = os.environ.copy()
            env.update(
                {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "GDAL_DATA": str(WORKSPACE_ROOT / "work/lane_b_geo_env/Library/share/gdal"),
                    "PROJ_DATA": str(WORKSPACE_ROOT / "work/lane_b_geo_env/Library/share/proj"),
                    "MPLCONFIGDIR": str(NOTEBOOK_OUTPUT / "matplotlib_cache"),
                }
            )
            return env

        def run_logged(name: str, arguments: list[str]) -> dict:
            started = time.perf_counter()
            result = subprocess.run(
                [str(GEO_PYTHON), *arguments],
                cwd=PROJECT_ROOT,
                env=geo_environment(),
                text=True,
                capture_output=True,
            )
            elapsed = time.perf_counter() - started
            log_path = REPORT_ROOT / f"{name}.log"
            log_path.write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{name} failed; inspect {log_path}")
            tail = [line for line in result.stdout.splitlines() if line.strip()][-8:]
            return {"step": name, "seconds": elapsed, "log": str(log_path), "tail": "\n".join(tail)}

        rerun_records = []
        if RUN_PROFILE == "full":
            commands = [
                (
                    "01_belle_v2_block_sensitivity",
                    ["src/run_lane_b_block_sensitivity.py", "--config", str(block_config)],
                    FULL_RUN_ROOT / "belle_v2_block_sensitivity/LANE_B_BLOCK_SENSITIVITY_REPORT.json",
                ),
                (
                    "02_belle_v3_extended",
                    ["src/run_lane_b_configured_experiment.py", "--config", str(belle_v3_config),
                     "--require-existing-registries"],
                    FULL_RUN_ROOT / "belle_v3/spatial_cv/LANE_B_PROTOCOL_REPORT.json",
                ),
                (
                    "03_frh04_mainland_external",
                    ["src/run_lane_b_configured_experiment.py", "--config", str(external_config),
                     "--require-existing-registries"],
                    FULL_RUN_ROOT / "frh04_mainland/spatial_cv/LANE_B_PROTOCOL_REPORT.json",
                ),
            ]
            for name, arguments, checkpoint in commands:
                if checkpoint.exists() and not FORCE_RERUN:
                    record = {
                        "step": name,
                        "seconds": 0.0,
                        "log": "completed checkpoint",
                        "tail": f"reusing {checkpoint.relative_to(PROJECT_ROOT)}",
                    }
                else:
                    record = run_logged(name, arguments)
                rerun_records.append(record)
                print(f"{name}: {record['seconds']:.1f}s")
                print(record["tail"])
        else:
            print("verify profile: model fitting skipped; canonical reports will be audited.")
        rerun_timing = pd.DataFrame(rerun_records)
        display(rerun_timing if len(rerun_timing) else pd.DataFrame({"profile": [RUN_PROFILE]}))
        """
    ),
    md(
        r"""
        ## 5. Assemble the integrated result table

        The four-band sensitivity and both ten-band studies are normalized into one tidy table.
        Full mode also asserts numerical equality between canonical and freshly recomputed metrics.
        """
    ),
    code(
        r"""
        CANONICAL = {
            "Belle-Île v2": PROJECT_ROOT / "outputs/lane_b_v3/block_sensitivity/"
            "LANE_B_BLOCK_SENSITIVITY_REPORT.json",
            "Belle-Île v3": PROJECT_ROOT / "outputs/lane_b_v3/extended_bands/spatial_cv/"
            "LANE_B_PROTOCOL_REPORT.json",
            "FRH04 mainland": PROJECT_ROOT / "outputs/lane_b_external/"
            "frh04_mainland_cell_17_453_2017/spatial_cv/LANE_B_PROTOCOL_REPORT.json",
        }
        RERUN = {
            "Belle-Île v2": FULL_RUN_ROOT / "belle_v2_block_sensitivity/"
            "LANE_B_BLOCK_SENSITIVITY_REPORT.json",
            "Belle-Île v3": FULL_RUN_ROOT / "belle_v3/spatial_cv/LANE_B_PROTOCOL_REPORT.json",
            "FRH04 mainland": FULL_RUN_ROOT / "frh04_mainland/spatial_cv/LANE_B_PROTOCOL_REPORT.json",
        }
        BANDS = {"Belle-Île v2": 4, "Belle-Île v3": 10, "FRH04 mainland": 10}

        def summary_records(path: Path, dataset: str) -> list[dict]:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "condition_summary_by_block_size" in payload:
                evaluations = {
                    block: {"condition_summary": summary}
                    for block, summary in payload["condition_summary_by_block_size"].items()
                }
            else:
                evaluations = payload["evaluations"]
            rows = []
            for block_key, evaluation in evaluations.items():
                for condition, metrics in evaluation["condition_summary"].items():
                    rows.append(
                        {
                            "dataset": dataset,
                            "bands": BANDS[dataset],
                            "block_m": int(block_key.rstrip("m")),
                            "condition": condition,
                            "accuracy": metrics["accuracy"]["mean"],
                            "balanced_accuracy": metrics["balanced_accuracy"]["mean"],
                            "macro_f1": metrics["macro_f1"]["mean"],
                            "weighted_f1": metrics["weighted_f1"]["mean"],
                            "kappa": metrics["kappa"]["mean"],
                        }
                    )
            return rows

        active_paths = RERUN if RUN_PROFILE == "full" else CANONICAL
        metrics = pd.DataFrame(
            row for dataset, path in active_paths.items() for row in summary_records(path, dataset)
        ).sort_values(["dataset", "block_m", "condition"]).reset_index(drop=True)
        metrics["condition_label"] = metrics["condition"].map(CONDITION_LABELS)
        display(metrics.style.format({column: "{:.4f}" for column in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa"]}))

        if RUN_PROFILE == "full":
            canonical_metrics = pd.DataFrame(
                row for dataset, path in CANONICAL.items() for row in summary_records(path, dataset)
            )
            keys = ["dataset", "bands", "block_m", "condition"]
            compared = canonical_metrics.merge(metrics, on=keys, suffixes=("_canonical", "_rerun"))
            numeric = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa"]
            max_abs_difference = max(
                float((compared[f"{column}_canonical"] - compared[f"{column}_rerun"]).abs().max())
                for column in numeric
            )
            print(f"maximum canonical-vs-rerun metric difference = {max_abs_difference:.3e}")
            if max_abs_difference > 1e-12:
                raise AssertionError("Full rerun did not reproduce canonical metrics.")
        """
    ),
    code(
        r"""
        if RUN_PROFILE == "full":
            canonical_feature_dirs = {
                "Belle-Île v3": PROJECT_ROOT / "outputs/lane_b_v3/extended_bands/features",
                "FRH04 mainland": PROJECT_ROOT / "outputs/lane_b_external/"
                "frh04_mainland_cell_17_453_2017/features",
            }
            rerun_feature_dirs = {
                "Belle-Île v3": FULL_RUN_ROOT / "belle_v3/features",
                "FRH04 mainland": FULL_RUN_ROOT / "frh04_mainland/features",
            }
            tensor_comparison = []
            for dataset in canonical_feature_dirs:
                for condition in CONDITION_ORDER:
                    name = f"features_{condition}.npz"
                    with np.load(canonical_feature_dirs[dataset] / name, allow_pickle=False) as left:
                        left_ids, left_features = left["ids"], left["features"]
                    with np.load(rerun_feature_dirs[dataset] / name, allow_pickle=False) as right:
                        right_ids, right_features = right["ids"], right["features"]
                    exact = np.array_equal(left_ids, right_ids) and np.array_equal(
                        left_features, right_features, equal_nan=True
                    )
                    tensor_comparison.append({"dataset": dataset, "condition": condition, "exact": exact})
                    if not exact:
                        raise AssertionError(f"Tensor rerun mismatch: {dataset} {condition}")
            display(pd.DataFrame(tensor_comparison))
        else:
            print("Tensor rerun comparison is available in full profile.")
        """
    ),
    md("## 6. Paper-ready figures and paired effects"),
    code(
        r"""
        plt.style.use("seaborn-v0_8-whitegrid")
        figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True, constrained_layout=True)
        dataset_order = ["Belle-Île v2", "Belle-Île v3", "FRH04 mainland"]
        for axis, dataset in zip(axes, dataset_order):
            subset = metrics[metrics["dataset"] == dataset]
            for condition in CONDITION_ORDER:
                current = subset[subset["condition"] == condition].sort_values("block_m")
                axis.plot(
                    current["block_m"] / 1000,
                    current["macro_f1"],
                    marker="o",
                    linewidth=2.2,
                    markersize=6,
                    label=CONDITION_LABELS[condition],
                    color=COLORS[condition],
                )
            axis.set_title(f"{dataset} · {BANDS[dataset]} bands", weight="bold")
            axis.set_xlabel("spatial block (km)")
            axis.set_xticks([1, 2, 5])
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("mean macro-F1")
        handles, labels = axes[-1].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        figure.suptitle("Direction 3 · Classification sensitivity to CRS, kernel and block size", weight="bold", fontsize=15)
        macro_png = FIGURE_ROOT / "macro_f1_by_scale.png"
        macro_svg = FIGURE_ROOT / "macro_f1_by_scale.svg"
        figure.savefig(macro_png, dpi=240, bbox_inches="tight")
        figure.savefig(macro_svg, bbox_inches="tight")
        plt.show()
        """
    ),
    code(
        r"""
        def delta_records(path: Path, dataset: str) -> list[dict]:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "paired_deltas_by_block_size" in payload:
                evaluations = {
                    block: {"paired_deltas": values}
                    for block, values in payload["paired_deltas_by_block_size"].items()
                }
            else:
                evaluations = payload["evaluations"]
            rows = []
            for block_key, evaluation in evaluations.items():
                for condition, effect in evaluation["paired_deltas"].items():
                    metric = effect["metrics"]["macro_f1"]
                    low, high = metric["bootstrap_95pct_interval_for_mean"]
                    rows.append(
                        {
                            "dataset": dataset,
                            "block_m": int(block_key.rstrip("m")),
                            "condition": condition,
                            "delta_macro_f1": metric["mean"],
                            "ci_low": low,
                            "ci_high": high,
                            "prediction_disagreement": effect["prediction_disagreement_fraction"]["mean"],
                        }
                    )
            return rows

        deltas = pd.DataFrame(
            row for dataset, path in active_paths.items() for row in delta_records(path, dataset)
        )
        deltas = deltas[deltas["condition"].str.startswith("lambert")].copy()
        deltas["condition_label"] = deltas["condition"].map(CONDITION_LABELS)
        display(deltas.style.format({"delta_macro_f1": "{:+.4f}", "ci_low": "{:+.4f}", "ci_high": "{:+.4f}", "prediction_disagreement": "{:.2%}"}))

        figure, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True, constrained_layout=True)
        offsets = {"lambert93_nearest": -0.10, "lambert93_bilinear": 0.10}
        for axis, dataset in zip(axes, dataset_order):
            subset = deltas[deltas["dataset"] == dataset]
            for condition in ("lambert93_nearest", "lambert93_bilinear"):
                current = subset[subset["condition"] == condition].sort_values("block_m")
                x = current["block_m"] / 1000 + offsets[condition]
                y = current["delta_macro_f1"]
                axis.errorbar(
                    x,
                    y,
                    yerr=[y - current["ci_low"], current["ci_high"] - y],
                    fmt="o",
                    capsize=4,
                    linewidth=1.8,
                    color=COLORS[condition],
                    label=CONDITION_LABELS[condition],
                )
            axis.axhline(0, color="#263238", linewidth=1.1)
            axis.set_title(dataset, weight="bold")
            axis.set_xlabel("spatial block (km)")
            axis.set_xticks([1, 2, 5])
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Δ macro-F1 vs UTM30 nearest")
        handles, labels = axes[-1].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
        figure.suptitle("Paired processing effects with descriptive 95% bootstrap intervals", weight="bold", fontsize=15)
        delta_png = FIGURE_ROOT / "macro_f1_paired_deltas.png"
        delta_svg = FIGURE_ROOT / "macro_f1_paired_deltas.svg"
        figure.savefig(delta_png, dpi=240, bbox_inches="tight")
        figure.savefig(delta_svg, bbox_inches="tight")
        plt.show()
        """
    ),
    code(
        r"""
        feature_report_paths = {
            "Belle-Île v3": (
                FULL_RUN_ROOT / "belle_v3/features/LANE_B_FEATURE_REPORT.json"
                if RUN_PROFILE == "full"
                else PROJECT_ROOT / "outputs/lane_b_v3/extended_bands/features/LANE_B_FEATURE_REPORT.json"
            ),
            "FRH04 mainland": (
                FULL_RUN_ROOT / "frh04_mainland/features/LANE_B_FEATURE_REPORT.json"
                if RUN_PROFILE == "full"
                else PROJECT_ROOT / "outputs/lane_b_external/frh04_mainland_cell_17_453_2017/"
                "features/LANE_B_FEATURE_REPORT.json"
            ),
        }
        feature_rows = []
        for dataset, path in feature_report_paths.items():
            report = json.loads(path.read_text(encoding="utf-8"))
            if not report["native_grid_control_exact"]:
                raise AssertionError(f"Native control is not exact: {dataset}")
            for comparison, values in report["comparisons"].items():
                feature_rows.append(
                    {
                        "dataset": dataset,
                        "comparison": comparison,
                        "mae_dn": values["mean_absolute_difference"],
                        "mae_reflectance": values["mean_absolute_difference_reflectance"],
                        "rmse_dn": values["root_mean_square_difference"],
                    }
                )
        feature_effects = pd.DataFrame(feature_rows)
        display(feature_effects.style.format({"mae_dn": "{:.3f}", "mae_reflectance": "{:.6f}", "rmse_dn": "{:.3f}"}))

        plotted = feature_effects[feature_effects["comparison"] != "native_kernel_control"].copy()
        plotted["label"] = plotted["comparison"].str.replace("_", " ")
        figure, axis = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
        for index, dataset in enumerate(["Belle-Île v3", "FRH04 mainland"]):
            current = plotted[plotted["dataset"] == dataset]
            positions = np.arange(len(current)) + (index - 0.5) * 0.32
            axis.bar(positions, current["mae_reflectance"], width=0.32, label=dataset)
        axis.set_xticks(np.arange(3), plotted[plotted["dataset"] == "Belle-Île v3"]["label"], rotation=12, ha="right")
        axis.set_ylabel("mean absolute reflectance difference")
        axis.set_title("Feature-space effect after reprojection and resampling", weight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
        feature_png = FIGURE_ROOT / "feature_shift.png"
        feature_svg = FIGURE_ROOT / "feature_shift.svg"
        figure.savefig(feature_png, dpi=240, bbox_inches="tight")
        figure.savefig(feature_svg, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        r"""
        ## 7. Study-area map and web-layer contract

        The deterministic publication rendering requires no online basemap. Full WGS84 GeoJSON
        layers are exported separately for a later ArcGIS Maps SDK or MapLibre GitHub Pages
        application, with attribution and basemap policy handled by that frontend.
        """
    ),
    code(
        r"""
        map_result = subprocess.run(
            [
                str(GEO_PYTHON),
                "src/render_direction3_study_areas.py",
                "--output-directory",
                str(FIGURE_ROOT),
            ],
            cwd=PROJECT_ROOT,
            env=geo_environment(),
            text=True,
            capture_output=True,
            check=True,
        )
        print(map_result.stdout)
        display(Image(filename=str(FIGURE_ROOT / "direction3_study_areas.png"), width=1100))
        """
    ),
    code(
        r"""
        interactive = px.line(
            metrics,
            x="block_m",
            y="macro_f1",
            color="condition_label",
            facet_col="dataset",
            markers=True,
            category_orders={"dataset": dataset_order},
            labels={"block_m": "Spatial block (m)", "macro_f1": "Mean macro-F1", "condition_label": "Condition"},
            title="Direction 3 — interactive CRS/resampling sensitivity",
        )
        interactive.update_layout(template="plotly_white", legend_orientation="h", legend_y=-0.22)
        interactive.for_each_annotation(lambda annotation: annotation.update(text=annotation.text.split("=")[-1]))
        interactive_path = INTERACTIVE_ROOT / "direction3_results.html"
        interactive.write_html(interactive_path, include_plotlyjs=True, full_html=True)
        print(f"self-contained interactive export: {interactive_path}")
        display(interactive)
        """
    ),
    md("## 8. Machine-readable release and conclusion"),
    code(
        r"""
        metrics_path = ARTIFACT_ROOT / "direction3_metrics.csv"
        deltas_path = ARTIFACT_ROOT / "direction3_macro_f1_deltas.csv"
        features_path = ARTIFACT_ROOT / "direction3_feature_effects.csv"
        metrics.to_csv(metrics_path, index=False)
        deltas.to_csv(deltas_path, index=False)
        feature_effects.to_csv(features_path, index=False)
        (TABLE_ROOT / "direction3_metrics.tex").write_text(
            metrics[["dataset", "bands", "block_m", "condition_label", "accuracy", "balanced_accuracy", "macro_f1"]]
            .to_latex(index=False, float_format=lambda value: f"{value:.4f}"),
            encoding="utf-8",
        )

        v2 = deltas[deltas["dataset"] == "Belle-Île v2"]
        sign_flip = (
            (v2[v2["block_m"] == 1000]["delta_macro_f1"] > 0).all()
            and (v2[v2["block_m"].isin([2000, 5000])]["delta_macro_f1"] < 0).all()
        )
        belle_v3 = deltas[deltas["dataset"] == "Belle-Île v3"]
        belle_intervals_containing_zero = int(
            ((belle_v3["ci_low"] <= 0) & (belle_v3["ci_high"] >= 0)).sum()
        )
        external = deltas[deltas["dataset"] == "FRH04 mainland"]
        external_5km_below_zero = bool(
            (external[external["block_m"] == 5000]["ci_high"] < 0).all()
        )
        conclusion = {
            "four_band_sign_flip_across_scale": bool(sign_flip),
            "belle_v3_intervals_containing_zero": belle_intervals_containing_zero,
            "belle_v3_interval_count": int(len(belle_v3)),
            "external_both_5km_intervals_below_zero": external_5km_below_zero,
            "native_controls_exact": True,
            "interpretation": (
                "Reprojection changes features and predictions, but the classification effect "
                "depends on bands, spatial blocks, region and kernel; no universal CRS ranking is supported."
            ),
        }

        release_files = [
            metrics_path,
            deltas_path,
            features_path,
            TABLE_ROOT / "direction3_metrics.tex",
            FIGURE_ROOT / "macro_f1_by_scale.png",
            FIGURE_ROOT / "macro_f1_paired_deltas.png",
            FIGURE_ROOT / "feature_shift.png",
            FIGURE_ROOT / "direction3_study_areas.png",
            INTERACTIVE_ROOT / "direction3_results.html",
        ]
        record = {
            "status": "completed",
            "profile": RUN_PROFILE,
            "environment": environment,
            "source_file_count_verified": int(len(integrity)),
            "source_bytes_verified": int(integrity["bytes"].sum()),
            "conclusion": conclusion,
            "files": [
                {
                    "path": str(path.relative_to(PROJECT_ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in release_files
            ],
        }
        record_path = REPORT_ROOT / "direction3_reproducibility_record.json"
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        display(Markdown("### Reproduced conclusion\n\n" + conclusion["interpretation"]))
        display(pd.DataFrame(record["files"]))
        print(record_path)
        """
    ),
    md(
        r"""
        ## How to rerun

        From the project root, execute the notebook with the dedicated geospatial environment
        available at the workspace path recorded above. The published `RUNNED` copy uses
        `CROP_DIRECTION3_PROFILE=full`. For a quick integrity audit, set the variable to `verify`.

        The next research notebook will consume only the machine-readable outputs from this
        notebook and add field-boundary segmentation. The final crop-classification notebook will
        then estimate the separate and interacting effects of segmentation quality and raster
        reprojection.
        """
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "direction": "3",
        "run_profile_default": "full",
        "license": "Project code license; source-data licenses apply separately",
    },
)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
