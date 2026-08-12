"""Prepare a labelled parcel layer for another Lane B region or year."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--geometry", required=True)
    result.add_argument("--index", required=True)
    result.add_argument("--class-mapping", required=True)
    result.add_argument("--study-id", required=True)
    result.add_argument("--geometry-id-column", default="ID")
    result.add_argument("--index-id-column", default="id")
    result.add_argument("--index-class-code-column", default="CODE_CULTU")
    result.add_argument("--mapping-code-column", default="code")
    result.add_argument("--mapping-class-id-column", default="id")
    result.add_argument("--mapping-class-name-column", default="classname")
    result.add_argument("--output-directory", required=True)
    return result


def prepare(args: argparse.Namespace) -> dict:
    geometry = gpd.read_file(args.geometry)
    index = pd.read_csv(args.index)
    mapping = pd.read_csv(args.class_mapping)
    if geometry.crs is None:
        raise ValueError("Source parcel geometry has no CRS.")
    if geometry[args.geometry_id_column].duplicated().any():
        raise ValueError("Geometry parcel IDs are not unique.")
    if index[args.index_id_column].duplicated().any():
        raise ValueError("Index parcel IDs are not unique.")
    if mapping[args.mapping_code_column].duplicated().any():
        raise ValueError("Class-mapping codes are not unique.")

    labels = mapping[
        [
            args.mapping_code_column,
            args.mapping_class_id_column,
            args.mapping_class_name_column,
        ]
    ].rename(
        columns={
            args.mapping_code_column: "crop_code",
            args.mapping_class_id_column: "class_id",
            args.mapping_class_name_column: "class_name",
        }
    )
    records = index[
        [args.index_id_column, args.index_class_code_column]
    ].rename(
        columns={
            args.index_id_column: "parcel_id",
            args.index_class_code_column: "crop_code",
        }
    )
    records = records.merge(labels, on="crop_code", how="inner", validate="many_to_one")
    geometry = geometry.rename(columns={args.geometry_id_column: "parcel_id"})
    geometry["parcel_id"] = geometry["parcel_id"].astype(records["parcel_id"].dtype)
    joined = geometry.merge(records, on="parcel_id", how="inner", validate="one_to_one")
    joined = joined[
        ["parcel_id", "crop_code", "class_id", "class_name", "geometry"]
    ].sort_values("parcel_id", kind="stable")
    if joined.empty:
        raise ValueError("No parcel IDs matched geometry and index.")
    if joined["parcel_id"].duplicated().any():
        raise RuntimeError("Prepared parcel IDs are not unique.")
    if not joined.geometry.is_valid.all():
        raise RuntimeError("Prepared parcel layer contains invalid geometries.")

    output_directory = Path(args.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    parcel_path = output_directory / f"{args.study_id}_parcels.gpkg"
    label_path = output_directory / f"{args.study_id}_labels.csv"
    joined.to_file(parcel_path, layer="parcels", driver="GPKG")
    joined.drop(columns="geometry").to_csv(label_path, index=False)
    report = {
        "status": "completed",
        "study_id": args.study_id,
        "source_geometry_count": int(len(geometry)),
        "source_index_count": int(len(index)),
        "matched_parcel_count": int(len(joined)),
        "crs": joined.crs.to_string(),
        "bounds": [float(value) for value in joined.total_bounds],
        "parcel_file": str(parcel_path.resolve()),
        "label_file": str(label_path.resolve()),
        "class_counts": (
            joined.groupby(["class_id", "class_name"], observed=True)
            .size()
            .rename("parcels")
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    (output_directory / "PARCEL_PREPARATION.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    print(json.dumps(prepare(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
