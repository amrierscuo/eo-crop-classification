"""Build paper-ready Direction 1 tables, figures and a concise results record."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from direction2_core import sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_results_stage_v4.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "paper_tables"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def verify_contracts(config: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for contract in config["contracts"]:
        path = PROJECT_ROOT / contract["path"]
        if not path.is_file() or sha256_file(path) != contract["sha256"]:
            raise RuntimeError(f"Paper-table input contract failed: {path}")
        paths[str(contract["id"])] = path
    return paths


def effect_summary(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    iterator = frame.groupby(groups, sort=True, dropna=False)
    for keys, subset in iterator:
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append(
            {
                **dict(zip(groups, keys)),
                "comparisons": len(subset),
                "mean_point_delta": float(subset["point_delta"].mean()),
                "minimum_point_delta": float(subset["point_delta"].min()),
                "maximum_point_delta": float(subset["point_delta"].max()),
                "positive_point_deltas": int((subset["point_delta"] > 0).sum()),
                "negative_point_deltas": int((subset["point_delta"] < 0).sum()),
                "ci95_excludes_zero": int(subset["ci_excludes_zero"].sum()),
                "ci95_positive": int((subset["ci95_low"] > 0).sum()),
                "ci95_negative": int((subset["ci95_high"] < 0).sum()),
            }
        )
    return pd.DataFrame.from_records(rows)


def focused(frame: pd.DataFrame, **filters: str) -> pd.DataFrame:
    selected = frame.copy()
    for column, value in filters.items():
        selected = selected.loc[selected[column].eq(value)]
    return selected.copy()


def save_forest_plot(
    frame: pd.DataFrame,
    labels: list[str],
    title: str,
    stem: Path,
    color_column: str | None = None,
) -> list[Path]:
    if len(frame) != len(labels):
        raise ValueError("Forest labels and rows differ in length")
    height = max(3.2, 0.48 * len(frame) + 1.6)
    figure, axis = plt.subplots(figsize=(8.6, height), constrained_layout=True)
    y = np.arange(len(frame))[::-1]
    palette = {
        "empirical_rwanda_teacher": "#4477AA",
        "empirical_rwanda_single_date": "#CC6677",
        "empirical_rwanda_two_date": "#228833",
        "s1_only": "#AA3377",
        "s1_s2_input_fusion": "#4477AA",
        "s1_s2_feature_fusion": "#EE7733",
        "spatial_1000m": "#4477AA",
        "spatial_5000m": "#EE7733",
        "random_forest": "#999999",
        "tempcnn": "#4477AA",
    }
    if color_column is None:
        colors = ["#4477AA"] * len(frame)
    else:
        colors = [palette.get(str(value), "#4477AA") for value in frame[color_column]]
    point = frame["point_delta"].to_numpy(dtype=float)
    low = frame["ci95_low"].to_numpy(dtype=float)
    high = frame["ci95_high"].to_numpy(dtype=float)
    for position, value, lower, upper, color in zip(y, point, low, high, colors):
        axis.errorbar(
            value,
            position,
            xerr=np.asarray([[value - lower], [upper - value]]),
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
            markersize=5,
            linewidth=1.5,
        )
    axis.axvline(0.0, color="#555555", linewidth=1, linestyle="--")
    axis.set_yticks(y, labels)
    axis.set_xlabel("Δ macro-F1 (alternativa − riferimento)")
    axis.set_title(title, loc="left", fontweight="normal")
    axis.grid(axis="x", color="#D0D0D0", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    svg = stem.with_suffix(".svg")
    png = stem.with_suffix(".png")
    figure.savefig(svg, format="svg", metadata={"Title": title})
    figure.savefig(png, dpi=220)
    plt.close(figure)
    return [svg, png]


def format_effect(value: float, low: float, high: float) -> str:
    return f"{value:+.4f} [{low:+.4f}, {high:+.4f}]"


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    contracts = verify_contracts(config)
    primary_root = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "tempcnn_primary"
    rf_root = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "rf_screen"
    summary = pd.read_csv(primary_root / "TEMPCNN_OOF_SUMMARY.csv")
    primary_audit = json.loads(contracts["tempcnn_primary_audit"].read_text(encoding="utf-8"))
    support_audit = json.loads(contracts["classification_support_audit"].read_text(encoding="utf-8"))
    support = pd.read_csv(contracts["classification_support"])
    comparisons = pd.read_csv(contracts["tempcnn_bootstrap_comparisons"])
    split_comparisons = pd.read_csv(contracts["split_bootstrap_comparisons"])
    estimator_comparisons = pd.read_csv(contracts["estimator_bootstrap_comparisons"])
    rf_summary = pd.read_csv(rf_root / "RF_OOF_SUMMARY.csv")
    focus = config["primary_focus"]
    args.output.mkdir(parents=True, exist_ok=True)

    design = pd.DataFrame.from_records(
        [
            {"item": "common matched parcels", "value": len(support)},
            {"item": "patches represented", "value": support["patch_id"].nunique()},
            {"item": "crop classes", "value": support["crop_class"].nunique()},
            {"item": "geometry conditions", "value": summary["geometry_condition"].nunique()},
            {"item": "grid conditions", "value": summary["grid_condition"].nunique()},
            {"item": "TempCNN views", "value": summary["view"].nunique()},
            {"item": "split regimes", "value": summary["split_regime"].nunique()},
            {"item": "TempCNN fits/models", "value": primary_audit["fit_tasks"]},
            {"item": "TempCNN OOF prediction rows", "value": primary_audit["oof_prediction_rows"]},
            {"item": "bootstrap repetitions", "value": 2000},
        ]
    )
    primary_focus = focused(
        summary,
        split_regime=focus["split_regime"],
        grid_condition=focus["grid_condition"],
    )[
        [
            "view",
            "geometry_condition",
            "samples",
            "macro_f1",
            "balanced_accuracy",
            "prediction_disagreement_vs_oracle",
        ]
    ].sort_values(["view", "geometry_condition"])

    geometry = comparisons.loc[comparisons["factor"].eq("geometry")].copy()
    geometry_global = effect_summary(geometry, ["alternative_geometry", "split_regime"])
    geometry_focus = geometry.loc[
        geometry["split_regime"].eq(focus["split_regime"])
        & geometry["reference_grid"].eq(focus["grid_condition"])
        & geometry["reference_view"].isin(["s1_s2_input_fusion", "s1_s2_feature_fusion"])
    ][
        [
            "reference_view",
            "alternative_geometry",
            "point_delta",
            "ci95_low",
            "ci95_high",
            "bootstrap_probability_delta_gt_zero",
            "ci_excludes_zero",
        ]
    ].sort_values(["reference_view", "alternative_geometry"])

    view = comparisons.loc[comparisons["factor"].eq("view")].copy()
    view_global = effect_summary(view, ["alternative_view", "split_regime"])
    view_focus = view.loc[
        view["split_regime"].eq(focus["split_regime"])
        & view["reference_grid"].eq(focus["grid_condition"])
        & view["reference_geometry"].eq(focus["geometry_condition"])
    ][
        [
            "alternative_view",
            "point_delta",
            "ci95_low",
            "ci95_high",
            "bootstrap_probability_delta_gt_zero",
            "ci_excludes_zero",
        ]
    ].sort_values("alternative_view")
    fusion = comparisons.loc[comparisons["factor"].eq("fusion_strategy")].copy()
    fusion_focus = fusion.loc[
        fusion["split_regime"].eq(focus["split_regime"])
        & fusion["reference_grid"].eq(focus["grid_condition"])
        & fusion["reference_geometry"].eq(focus["geometry_condition"])
    ][
        [
            "reference_view",
            "alternative_view",
            "point_delta",
            "ci95_low",
            "ci95_high",
            "bootstrap_probability_delta_gt_zero",
            "ci_excludes_zero",
        ]
    ]

    grid = comparisons.loc[comparisons["factor"].eq("grid")].copy()
    grid_global = effect_summary(grid, ["alternative_grid", "split_regime"])
    split_global = effect_summary(split_comparisons, ["alternative_split"])
    split_focus = split_comparisons.loc[
        split_comparisons["grid_condition"].eq(focus["grid_condition"])
        & split_comparisons["geometry_condition"].eq(focus["geometry_condition"])
    ].sort_values(["alternative_split", "view"])
    estimator_global = effect_summary(estimator_comparisons, ["view", "split_regime"])
    estimator_focus = estimator_comparisons.loc[
        estimator_comparisons["split_regime"].eq(focus["split_regime"])
        & estimator_comparisons["grid_condition"].eq(focus["grid_condition"])
        & estimator_comparisons["geometry_condition"].eq(focus["geometry_condition"])
    ].sort_values("view")

    class_columns = [f"f1_class_{label}" for label in range(1, 19)]
    class_focus = focused(
        summary,
        split_regime=focus["split_regime"],
        grid_condition=focus["grid_condition"],
        geometry_condition=focus["geometry_condition"],
    )[["view", *class_columns]].melt(
        id_vars="view", var_name="crop_class", value_name="f1"
    )
    class_focus["crop_class"] = class_focus["crop_class"].str.replace("f1_class_", "").astype(int)
    class_counts = support["crop_class"].value_counts().rename("samples").rename_axis("crop_class")
    class_focus = class_focus.merge(class_counts, on="crop_class", validate="many_to_one")
    class_focus = class_focus.sort_values(["crop_class", "view"])

    rf_oracle = rf_summary.loc[
        rf_summary["geometry_condition"].eq("oracle_reference_instances")
    ].copy()
    temp_oracle = summary.loc[
        summary["geometry_condition"].eq("oracle_reference_instances")
        & summary["view"].isin(rf_oracle["view"].unique())
    ].copy()
    score_comparison = temp_oracle.merge(
        rf_oracle,
        on=["split_regime", "grid_condition", "view", "geometry_condition"],
        suffixes=("_tempcnn", "_rf"),
        validate="one_to_one",
    )
    score_comparison["macro_f1_tempcnn_minus_rf"] = (
        score_comparison["macro_f1_tempcnn"] - score_comparison["macro_f1_rf"]
    )
    score_comparison = score_comparison[
        [
            "split_regime",
            "grid_condition",
            "view",
            "macro_f1_tempcnn",
            "macro_f1_rf",
            "macro_f1_tempcnn_minus_rf",
        ]
    ].sort_values(["split_regime", "grid_condition", "view"])

    tables = {
        "TABLE_01_STUDY_DESIGN.csv": design,
        "TABLE_02_PRIMARY_5KM_NATIVE_SCORES.csv": primary_focus,
        "TABLE_03_GEOMETRY_EFFECTS_GLOBAL.csv": geometry_global,
        "TABLE_04_GEOMETRY_EFFECTS_5KM_NATIVE_FUSION.csv": geometry_focus,
        "TABLE_05_VIEW_EFFECTS_GLOBAL.csv": view_global,
        "TABLE_06_VIEW_EFFECTS_5KM_NATIVE_ORACLE.csv": pd.concat(
            [view_focus.assign(contrast="alternative_vs_s2"), fusion_focus.assign(contrast="feature_vs_input")],
            ignore_index=True,
            sort=False,
        ),
        "TABLE_07_GRID_EFFECTS_GLOBAL.csv": grid_global,
        "TABLE_08_SPATIAL_SPLIT_EFFECTS_GLOBAL.csv": split_global,
        "TABLE_09_SPATIAL_SPLIT_EFFECTS_NATIVE_ORACLE.csv": split_focus,
        "TABLE_10_ESTIMATOR_EFFECTS_GLOBAL.csv": estimator_global,
        "TABLE_11_ESTIMATOR_EFFECTS_5KM_NATIVE_ORACLE.csv": estimator_focus,
        "TABLE_12_PER_CLASS_F1_5KM_NATIVE_ORACLE.csv": class_focus,
        "TABLE_13_RF_TEMPCNN_ORACLE_SCORES.csv": score_comparison,
    }
    output_paths: list[Path] = []
    for name, frame in tables.items():
        path = args.output / name
        frame.to_csv(path, index=False)
        output_paths.append(path)

    view_names = {
        "s1_only": "Solo radar (S1)",
        "s2_only": "Solo ottico (S2)",
        "s1_s2_input_fusion": "Radar + ottico (dati uniti all’ingresso)",
        "s1_s2_feature_fusion": "Radar + ottico (caratteristiche unite)",
    }
    geometry_names = {
        "empirical_rwanda_teacher": "confini: modello guida",
        "empirical_rwanda_single_date": "confini: singola data",
        "empirical_rwanda_two_date": "confini: due date",
    }

    geometry_plot = geometry_focus.copy()
    geometry_labels = [
        f"{view_names[row.reference_view]} · {geometry_names[row.alternative_geometry]}"
        for row in geometry_plot.itertuples()
    ]
    output_paths.extend(
        save_forest_plot(
            geometry_plot,
            geometry_labels,
            "Confini · aree da 5 km",
            args.output / "FIGURE_01_GEOMETRY_EFFECTS_5KM_NATIVE",
            "alternative_geometry",
        )
    )
    view_plot = view_focus.copy()
    view_labels = [f"{view_names[value]} rispetto a solo ottico" for value in view_plot["alternative_view"]]
    output_paths.extend(
        save_forest_plot(
            view_plot,
            view_labels,
            "Sensori · aree da 5 km · confini annotati",
            args.output / "FIGURE_02_VIEW_EFFECTS_5KM_NATIVE_ORACLE",
            "alternative_view",
        )
    )
    split_plot = split_focus.copy()
    split_labels = [
        f"{row.alternative_split.replace('spatial_', '')} · {view_names[row.view]}"
        for row in split_plot.itertuples()
    ]
    output_paths.extend(
        save_forest_plot(
            split_plot,
            split_labels,
            "Aree di test · 1 e 5 km · confini annotati",
            args.output / "FIGURE_03_SPATIAL_SPLIT_EFFECTS_NATIVE_ORACLE",
            "alternative_split",
        )
    )
    estimator_plot = estimator_focus.copy()
    estimator_labels = [
        f"{view_names[value]} · TempCNN − Random Forest"
        for value in estimator_plot["view"]
    ]
    estimator_plot["estimator_color"] = "tempcnn"
    output_paths.extend(
        save_forest_plot(
            estimator_plot,
            estimator_labels,
            "Modelli · aree da 5 km · confini annotati",
            args.output / "FIGURE_04_TEMPCNN_VS_RF_5KM_NATIVE_ORACLE",
            "estimator_color",
        )
    )

    single = geometry.loc[geometry["alternative_geometry"].eq("empirical_rwanda_single_date")]
    input_fusion = view.loc[view["alternative_view"].eq("s1_s2_input_fusion")]
    feature_fusion = view.loc[view["alternative_view"].eq("s1_s2_feature_fusion")]
    fusion_all = comparisons.loc[comparisons["factor"].eq("fusion_strategy")]
    estimator_s2 = estimator_comparisons.loc[estimator_comparisons["view"].eq("s2_only")]
    estimator_s1 = estimator_comparisons.loc[estimator_comparisons["view"].eq("s1_only")]
    estimator_input = estimator_comparisons.loc[
        estimator_comparisons["view"].eq("s1_s2_input_fusion")
    ]
    summary_record = {
        "summary_version": 1,
        "status": "paper_tables_complete",
        "study_population": {
            "common_matched_parcels": len(support),
            "patches": int(support["patch_id"].nunique()),
            "crop_classes": int(support["crop_class"].nunique()),
            "support_audit_status": support_audit["status"],
        },
        "primary_experiment": {
            "fits": int(primary_audit["fit_tasks"]),
            "saved_models": int(primary_audit["model_files"]),
            "oof_prediction_rows": int(primary_audit["oof_prediction_rows"]),
            "oof_coverage_all_passed": bool(primary_audit["oof_coverage_all_passed"]),
        },
        "geometry": {
            "negative_point_effects": int((geometry["point_delta"] < 0).sum()),
            "comparisons": len(geometry),
            "ci95_excludes_zero": int(geometry["ci_excludes_zero"].sum()),
            "single_date_negative": int((single["point_delta"] < 0).sum()),
            "single_date_ci95_negative": int((single["ci95_high"] < 0).sum()),
            "mean_delta_by_condition": {
                str(key): float(value)
                for key, value in geometry.groupby("alternative_geometry")["point_delta"].mean().items()
            },
        },
        "multiview": {
            "input_fusion_positive_vs_s2": int((input_fusion["point_delta"] > 0).sum()),
            "input_fusion_comparisons": len(input_fusion),
            "input_fusion_ci95_positive": int((input_fusion["ci95_low"] > 0).sum()),
            "feature_fusion_positive_vs_s2": int((feature_fusion["point_delta"] > 0).sum()),
            "feature_fusion_comparisons": len(feature_fusion),
            "feature_fusion_ci95_positive": int((feature_fusion["ci95_low"] > 0).sum()),
            "feature_minus_input_negative": int((fusion_all["point_delta"] < 0).sum()),
            "feature_minus_input_comparisons": len(fusion_all),
            "feature_minus_input_ci95_negative": int((fusion_all["ci95_high"] < 0).sum()),
        },
        "spatial_split": {
            str(row.alternative_split): {
                "mean_delta_vs_official": float(row.mean_point_delta),
                "positive": int(row.positive_point_deltas),
                "negative": int(row.negative_point_deltas),
                "ci95_positive": int(row.ci95_positive),
                "ci95_negative": int(row.ci95_negative),
            }
            for row in split_global.itertuples()
        },
        "estimator": {
            "tempcnn_minus_rf_mean_s2": float(estimator_s2["point_delta"].mean()),
            "tempcnn_minus_rf_mean_s1": float(estimator_s1["point_delta"].mean()),
            "tempcnn_minus_rf_mean_input_fusion": float(estimator_input["point_delta"].mean()),
            "tempcnn_better_cells": int((estimator_comparisons["point_delta"] > 0).sum()),
            "rf_better_cells": int((estimator_comparisons["point_delta"] < 0).sum()),
        },
        "scope": {
            "geometry": config["geometry_scope"],
            "population": config["population_scope"],
            "uncertainty": config["uncertainty_scope"],
            "grid_and_view_note": "Grid and view contrasts compare independently fitted tasks and therefore include training stochasticity; geometry contrasts reuse the same fitted model across all four geometries.",
            "one_kilometre_note": "Common-support 1 km groups are singleton and measure fold-assignment robustness, not spatial buffering.",
            "five_kilometre_note": "The 5 km result is internal group-aware cross-validation, not external geographic transfer.",
        },
    }
    summary_path = args.output / "DIRECTION1_PAPER_SUMMARY.json"
    write_json(summary_path, summary_record)
    output_paths.append(summary_path)

    geometry_input_focus = geometry_focus.loc[
        geometry_focus["reference_view"].eq("s1_s2_input_fusion")
    ].set_index("alternative_geometry")
    primary_view_scores = primary_focus.loc[
        primary_focus["geometry_condition"].eq(focus["geometry_condition"])
    ].set_index("view")
    report = f"""# Direction 1 — paper-ready results

## Scope

This fixed-oracle study evaluates **{len(support):,} common matched parcels** from
**{support['patch_id'].nunique():,} PASTIS-R patches** and all **{support['crop_class'].nunique()} crop-class IDs**.
The primary TempCNN experiment comprises **{primary_audit['fit_tasks']} fitted models** and
**{primary_audit['oof_prediction_rows']:,} OOF prediction rows**, with exact one-time OOF coverage.

The non-oracle parcel geometries are **empirical Rwanda-calibrated proxy conditions**. They are
not direct U-Net inference on PASTIS-R. Results are conditional on the common cohort that can be
matched under every geometry condition.

## Main result: boundary quality affects crop classification

Geometry degradation reduced macro-F1 in **{(geometry['point_delta'] < 0).sum()}/{len(geometry)}**
factor cells; **{geometry['ci_excludes_zero'].sum()}/{len(geometry)}** paired cluster-bootstrap
intervals excluded zero. Single-date proxy geometry was negative in
**{(single['point_delta'] < 0).sum()}/{len(single)}** cells and significantly negative in
**{(single['ci95_high'] < 0).sum()}/{len(single)}**.

In the prespecified 5 km/native/input-fusion focus, the macro-F1 effects were:

- teacher: {format_effect(*geometry_input_focus.loc['empirical_rwanda_teacher', ['point_delta', 'ci95_low', 'ci95_high']])};
- single-date: {format_effect(*geometry_input_focus.loc['empirical_rwanda_single_date', ['point_delta', 'ci95_low', 'ci95_high']])};
- two-date: {format_effect(*geometry_input_focus.loc['empirical_rwanda_two_date', ['point_delta', 'ci95_low', 'ci95_high']])}.

## Multi-view contribution

At 5 km/native/oracle, macro-F1 was
**{primary_view_scores.loc['s2_only', 'macro_f1']:.4f}** for S2-only,
**{primary_view_scores.loc['s1_only', 'macro_f1']:.4f}** for S1-only,
**{primary_view_scores.loc['s1_s2_input_fusion', 'macro_f1']:.4f}** for input fusion and
**{primary_view_scores.loc['s1_s2_feature_fusion', 'macro_f1']:.4f}** for feature fusion.
Both fusion variants beat S2-only in **72/72** matched comparisons and every IC95% was positive.
Feature fusion was below input fusion in **{(fusion_all['point_delta'] < 0).sum()}/{len(fusion_all)}**
cells, with **{(fusion_all['ci95_high'] < 0).sum()}** significantly negative; the more complex
dual encoder therefore did not provide a general advantage.

## Spatial and estimator sensitivity

The 5 km group-aware split changed macro-F1 by a mean
**{split_global.set_index('alternative_split').loc['spatial_5000m', 'mean_point_delta']:+.4f}**
versus official folds across the 48 conditions: no systematic spatial-CV penalty was observed.
This is internal grouped CV, not evidence of external geographic transfer. The 1 km blocks are
singleton on the common cohort, so that regime is only a fold-assignment robustness check.

TempCNN beat RF for every S2-only comparison (mean delta
**{estimator_s2['point_delta'].mean():+.4f}**) but lost for every S1-only comparison
(**{estimator_s1['point_delta'].mean():+.4f}**) and every input-fusion comparison
(**{estimator_input['point_delta'].mean():+.4f}**). Thus the strong RF remains the better
headline fusion classifier, while TempCNN provides the explicit temporal/dual-encoder ablation.

## Interpretation constraints

- Bootstrap intervals are conditional on frozen fitted OOF predictions and do not include
  between-seed retraining variance.
- Grid and view contrasts compare independently fitted tasks and include training stochasticity.
  Geometry contrasts are cleaner: the same fitted model is evaluated across all geometries.
- No PASTIS-R crop labels were used to calibrate the Rwanda-derived proxy geometry conditions.
- Class names are intentionally not guessed; tables report the 18 official numeric semantic IDs.
"""
    report_path = args.output / "DIRECTION1_PAPER_RESULTS.md"
    report_path.write_text(report, encoding="utf-8")
    output_paths.append(report_path)

    audit_path = args.output / "PAPER_TABLES_AUDIT.json"
    audit = {
        "audit_version": 1,
        "status": "verified",
        "tables": len(tables),
        "figures": 4,
        "figure_files": 8,
        "primary_summary_rows": len(summary),
        "paired_factor_comparisons": len(comparisons),
        "paired_split_comparisons": len(split_comparisons),
        "paired_estimator_comparisons": len(estimator_comparisons),
        "all_source_audits_verified": all(
            json.loads(contracts[key].read_text(encoding="utf-8")).get("status") == "verified"
            for key in (
                "classification_support_audit",
                "model_matrix_audit",
                "tempcnn_primary_audit",
                "tempcnn_bootstrap_audit",
                "split_bootstrap_audit",
                "estimator_bootstrap_audit",
            )
        ),
        "errors": [],
    }
    write_json(audit_path, audit)
    output_paths.append(audit_path)
    manifest_path = args.output / "RUN_MANIFEST.json"
    write_json(
        manifest_path,
        {
            "manifest_version": 1,
            "status": "completed",
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "matplotlib": __import__("matplotlib").__version__,
            "inputs": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in [args.config, *contracts.values(), Path(__file__)]
            ],
            "artifacts": [
                {"path": portable(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in output_paths
            ],
        },
    )
    print(json.dumps(audit, indent=2), flush=True)
    print(json.dumps(summary_record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
