"""Prepare a deterministic compact subset of an official BreizhCrops region."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "lane_b_external_frh04_mainland_subset.json"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    geometry_path = project_path(config["geometry"])
    index_path = project_path(config["index"])
    mapping_path = project_path(config["class_mapping"])
    geometry = gpd.read_file(geometry_path)
    index = pd.read_csv(index_path)
    mapping = pd.read_csv(mapping_path)
    if geometry.crs is None:
        raise ValueError("Official parcel layer has no CRS.")

    labels = mapping[["code", "id", "classname"]].rename(
        columns={"id": "class_id", "classname": "class_name"}
    )
    records = index.merge(labels, left_on="CODE_CULTU", right_on="code", how="inner")
    geometry["ID"] = geometry["ID"].astype("int64")
    records["id"] = records["id"].astype("int64")
    joined = geometry.merge(
        records[["id", "CODE_CULTU", "class_id", "class_name"]],
        left_on="ID",
        right_on="id",
        how="inner",
        validate="one_to_one",
        suffixes=("_geometry", "_index"),
    )
    if not (
        joined["CODE_CULTU_geometry"] == joined["CODE_CULTU_index"]
    ).all():
        raise RuntimeError("Crop codes disagree between geometry and L2A index.")

    projected = joined.to_crs(config["group_crs"])
    points = projected.geometry.representative_point()
    cell_size = float(config["cell_size_metres"])
    cell_x = np.floor(points.x.to_numpy() / cell_size).astype(np.int64)
    cell_y = np.floor(points.y.to_numpy() / cell_size).astype(np.int64)
    selected = joined[
        (cell_x == int(config["cell_x"])) & (cell_y == int(config["cell_y"]))
    ].copy()
    if selected.empty:
        raise RuntimeError("Configured compact cell contains no matched parcels.")
    selected = selected.rename(
        columns={
            "ID": "parcel_id",
            "CODE_CULTU_geometry": "crop_code",
        }
    )
    selected = selected[
        ["parcel_id", "crop_code", "class_id", "class_name", "geometry"]
    ].sort_values("parcel_id", kind="stable")
    if selected["parcel_id"].duplicated().any():
        raise RuntimeError("Selected parcel IDs are not unique.")
    invalid_before_repair = int((~selected.geometry.is_valid).sum())
    if invalid_before_repair:
        selected.geometry = selected.geometry.make_valid()
    if not selected.geometry.is_valid.all():
        raise RuntimeError("Selected subset still contains invalid geometries after repair.")
    if selected.geometry.is_empty.any():
        raise RuntimeError("Geometry repair produced an empty parcel geometry.")

    output_directory = project_path(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    study_id = config["study_id"]
    parcel_path = output_directory / f"{study_id}_parcels.gpkg"
    label_path = output_directory / f"{study_id}_labels.csv"
    selected.to_file(parcel_path, layer="parcels", driver="GPKG")
    selected.drop(columns="geometry").to_csv(label_path, index=False)
    class_counts = (
        selected.groupby(["class_id", "class_name"], observed=True)
        .size()
        .rename("parcels")
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "status": "completed",
        "version": config["version"],
        "study_id": study_id,
        "selection_rule": (
            "representative point falls in an absolute square cell of the "
            "declared projected CRS"
        ),
        "group_crs": config["group_crs"],
        "cell_size_metres": cell_size,
        "cell_x": int(config["cell_x"]),
        "cell_y": int(config["cell_y"]),
        "source_geometry_count": int(len(geometry)),
        "source_index_count": int(len(index)),
        "matched_region_count": int(len(joined)),
        "selected_parcel_count": int(len(selected)),
        "selected_crs": selected.crs.to_string(),
        "selected_bounds": [float(value) for value in selected.total_bounds],
        "invalid_geometry_count_before_make_valid": invalid_before_repair,
        "invalid_geometry_count_after_make_valid": int(
            (~selected.geometry.is_valid).sum()
        ),
        "class_counts": class_counts,
        "source_hashes": {
            "geometry_shp": sha256(geometry_path),
            "index": sha256(index_path),
            "class_mapping": sha256(mapping_path),
            "config": sha256(config_path),
        },
        "parcel_file": str(parcel_path.resolve()),
        "label_file": str(label_path.resolve()),
    }
    report_path = output_directory / f"{study_id}_PARCEL_PREPARATION.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
