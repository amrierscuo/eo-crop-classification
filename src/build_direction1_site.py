"""Build the deterministic static results site for Direction 1.

The public site contains only lightweight derived geometries, frozen result
tables, figures, notebooks, and provenance. Raw rasters and model checkpoints
are deliberately excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pyproj import Transformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "direction1_site_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def file_record(path: Path) -> dict[str, Any]:
    return {"path": relative(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def verify_contracts(config: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for contract in config["contracts"]:
        path = PROJECT_ROOT / contract["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen input: {path}")
        actual = sha256(path)
        expected = str(contract["sha256"]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen input hash mismatch for {relative(path)}: {actual} != {expected}"
            )
        records.append(file_record(path))
    return records


def native(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): native(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def transform_ring(
    transformer: Transformer,
    coordinates: Iterable[tuple[float, float]],
    precision: int,
) -> list[list[float]]:
    result: list[list[float]] = []
    for x, y in coordinates:
        longitude, latitude = transformer.transform(float(x), float(y))
        result.append([round(longitude, precision), round(latitude, precision)])
    return result


def feature_collection(features: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "FeatureCollection",
        "name": "Direction 1 PASTIS-R spatial registry",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }


def write_json(path: Path, payload: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        if compact:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def load_registries(config: dict[str, Any]) -> pd.DataFrame:
    sources = config["sources"]
    grid = pd.read_csv(PROJECT_ROOT / sources["grid_registry"])
    folds = pd.read_csv(PROJECT_ROOT / sources["spatial_fold_registry"])
    if grid["patch_id"].duplicated().any() or folds["patch_id"].duplicated().any():
        raise RuntimeError("Patch registries must contain one row per patch")
    merged = grid.merge(
        folds[
            [
                "patch_id",
                "spatial_fold_1000m",
                "spatial_fold_2000m",
                "spatial_fold_5000m",
            ]
        ],
        on="patch_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(grid) or len(grid) != len(folds):
        raise RuntimeError("Grid and fold registries do not have identical patch support")
    expected = {1, 2, 3, 4, 5}
    for column in ("official_fold", "spatial_fold_1000m", "spatial_fold_5000m"):
        if set(merged[column].astype(int).unique()) != expected:
            raise RuntimeError(f"Unexpected values in {column}")
    return merged.sort_values("patch_id", kind="stable").reset_index(drop=True)


def build_patch_geojson(
    frame: pd.DataFrame, transformer: Transformer, precision: int
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        x0 = float(row.l93_x_origin)
        y0 = float(row.l93_y_origin)
        x1 = x0 + float(row.l93_width) * float(row.l93_pixel_width)
        y1 = y0 + float(row.l93_height) * float(row.l93_pixel_height)
        ring = transform_ring(
            transformer,
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
            precision,
        )
        features.append(
            {
                "type": "Feature",
                "id": int(row.patch_id),
                "properties": {
                    "patch_id": int(row.patch_id),
                    "tile": str(row.tile).upper(),
                    "official_fold": int(row.official_fold),
                    "spatial_fold_1000m": int(row.spatial_fold_1000m),
                    "spatial_fold_5000m": int(row.spatial_fold_5000m),
                    "block_1000m_id": str(row.block_1000m_id),
                    "block_5000m_id": str(row.block_5000m_id),
                },
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    return feature_collection(features)


def build_block_geojson(
    frame: pd.DataFrame,
    transformer: Transformer,
    scale: int,
    precision: int,
) -> dict[str, Any]:
    block_id = f"block_{scale}m_id"
    column = f"block_{scale}m_column"
    row_column = f"block_{scale}m_row"
    spatial_fold = f"spatial_fold_{scale}m"
    features: list[dict[str, Any]] = []
    for feature_id, (identifier, group) in enumerate(frame.groupby(block_id, sort=True), start=1):
        fold_values = group[spatial_fold].astype(int).unique()
        if len(fold_values) != 1:
            raise RuntimeError(f"Block {identifier} crosses spatial folds")
        first = group.iloc[0]
        x0 = float(first["l93_anchor_x"]) + int(first[column]) * scale
        y0 = float(first["l93_anchor_y"]) - int(first[row_column]) * scale
        x1 = x0 + scale
        y1 = y0 - scale
        ring = transform_ring(
            transformer,
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
            precision,
        )
        official_folds = sorted(group["official_fold"].astype(int).unique().tolist())
        features.append(
            {
                "type": "Feature",
                "id": feature_id,
                "properties": {
                    "block_id": str(identifier),
                    "tile": str(first["tile"]).upper(),
                    "scale_m": scale,
                    "fold": int(fold_values[0]),
                    "patch_count": int(len(group)),
                    "official_fold_count": len(official_folds),
                    "official_folds": ", ".join(str(value) for value in official_folds),
                },
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    return feature_collection(features)


def build_results(config: dict[str, Any]) -> dict[str, Any]:
    paper_dir = PROJECT_ROOT / config["sources"]["paper_directory"]
    summary = json.loads((paper_dir / config["sources"]["paper_summary"]).read_text("utf-8"))
    table_map = {
        "TABLE_02_PRIMARY_5KM_NATIVE_SCORES.csv": "primary_5km_native_scores",
        "TABLE_04_GEOMETRY_EFFECTS_5KM_NATIVE_FUSION.csv": "geometry_5km_native_fusion",
        "TABLE_06_VIEW_EFFECTS_5KM_NATIVE_ORACLE.csv": "view_5km_native_oracle",
        "TABLE_08_SPATIAL_SPLIT_EFFECTS_GLOBAL.csv": "spatial_split_global",
        "TABLE_11_ESTIMATOR_EFFECTS_5KM_NATIVE_ORACLE.csv": "estimator_5km_native_oracle",
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "verified_direction1_results",
        "summary": summary,
        "tables": {},
    }
    for filename in config["sources"]["result_tables"]:
        result["tables"][table_map[filename]] = records(pd.read_csv(paper_dir / filename))
    belle_dir = PROJECT_ROOT / config["sources"]["belle_ile_direct_directory"]
    belle_decision = json.loads((belle_dir / "GATE_DECISION.json").read_text("utf-8"))
    result["external_belle_ile_gate"] = {
        "status": belle_decision["status"],
        "passed": bool(belle_decision["passed"]),
        "common_classification_parcels": int(
            belle_decision["common_support"]["classification_parcels"]
        ),
        "crop_classes_with_ten_common_matches": int(
            belle_decision["common_support"]["crop_classes_with_at_least_ten_matches"]
        ),
        "conditions": records(pd.read_csv(belle_dir / "CONDITION_SUMMARY.csv")),
    }
    return result


def build_site(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text("utf-8"))
    contract_records = verify_contracts(config)
    site_dir = PROJECT_ROOT / config["output_directory"]
    data_dir = site_dir / "data"
    assets_dir = site_dir / "assets"
    downloads_dir = site_dir / "downloads"
    for directory in (data_dir, assets_dir, downloads_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frame = load_registries(config)
    map_config = config["map"]
    transformer = Transformer.from_crs(
        map_config["source_crs"], map_config["target_crs"], always_xy=True
    )
    precision = int(map_config["coordinate_precision"])

    generated: list[Path] = []
    patches_path = data_dir / "patch_footprints.geojson"
    write_json(patches_path, build_patch_geojson(frame, transformer, precision), compact=True)
    generated.append(patches_path)

    block_counts: dict[str, int] = {}
    for scale in map_config["block_scales_metres"]:
        payload = build_block_geojson(frame, transformer, int(scale), precision)
        output = data_dir / f"blocks_{int(scale)}m.geojson"
        write_json(output, payload, compact=True)
        generated.append(output)
        block_counts[f"{int(scale)}m"] = len(payload["features"])

    results_path = data_dir / "results.json"
    write_json(results_path, build_results(config))
    generated.append(results_path)

    paper_dir = PROJECT_ROOT / config["sources"]["paper_directory"]
    for filename in config["sources"]["figures"]:
        destination = assets_dir / filename
        shutil.copyfile(paper_dir / filename, destination)
        generated.append(destination)
    belle_dir = PROJECT_ROOT / config["sources"]["belle_ile_direct_directory"]
    for filename in config["sources"]["belle_ile_direct_figures"]:
        destination = assets_dir / filename
        shutil.copyfile(belle_dir / filename, destination)
        generated.append(destination)
    for source_name in config["sources"]["downloads"]:
        source = PROJECT_ROOT / source_name
        destination = downloads_dir / source.name
        shutil.copyfile(source, destination)
        generated.append(destination)

    generated.extend(site_dir / filename for filename in ("index.html", "styles.css", "app.js"))
    generated.append(assets_dir / "spatial-analysis-icon.svg")
    missing_static = [path for path in generated if not path.is_file()]
    if missing_static:
        raise FileNotFoundError(f"Missing public site files: {missing_static}")

    provenance = {
        "schema_version": 1,
        "site_id": config["site_id"],
        "status": "verified",
        "frozen_contracts": contract_records,
        "scope": {
            "included": "Derived result tables, paper figures, notebooks, patch/block geometries and tool documentation.",
            "excluded": "Raw Sentinel-1/Sentinel-2 rasters, parcel masks, caches and model checkpoints.",
        },
    }
    provenance_path = data_dir / "provenance.json"
    write_json(provenance_path, provenance)
    generated.append(provenance_path)

    audit = {
        "schema_version": 1,
        "site_id": config["site_id"],
        "status": "verified",
        "patch_features": len(frame),
        "block_features": block_counts,
        "tiles": sorted(str(value).upper() for value in frame["tile"].unique()),
        "official_fold_counts": {
            str(key): int(value)
            for key, value in frame["official_fold"].value_counts().sort_index().items()
        },
        "artifacts": [file_record(path) for path in sorted(generated)],
    }
    audit_path = data_dir / "BUILD_AUDIT.json"
    write_json(audit_path, audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    audit = build_site(args.config.resolve())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
