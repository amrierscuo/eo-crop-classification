"""Join official Belle-Ile parcel geometry, index records, and class labels."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "lane_b_pilot"
SOURCE = ROOT / "source" / "breizhcrops"
OUTPUT = ROOT / "prepared"


def main() -> None:
    geometry = gpd.read_file(SOURCE / "2017" / "belle-ile.shp")
    index = pd.read_csv(SOURCE / "belle-ile.csv")
    mapping = pd.read_csv(SOURCE / "classmapping.csv")

    labels = mapping[["code", "id", "classname"]].rename(
        columns={"id": "class_id", "classname": "class_name"}
    )
    records = index.merge(labels, left_on="CODE_CULTU", right_on="code", how="inner")
    records["id"] = records["id"].astype("int64")
    geometry["ID"] = geometry["ID"].astype("int64")
    joined = geometry.merge(
        records[["id", "CODE_CULTU", "class_id", "class_name"]],
        left_on="ID",
        right_on="id",
        how="inner",
        validate="one_to_one",
    )
    joined = joined.rename(
        columns={"ID": "parcel_id", "CODE_CULTU_x": "code_cultu"}
    )
    if "CODE_CULTU_y" in joined.columns:
        if not (joined["code_cultu"] == joined["CODE_CULTU_y"]).all():
            raise RuntimeError("Crop codes disagree between shapefile and index.")
        joined = joined.drop(columns=["CODE_CULTU_y"])
    joined = joined.drop(columns=["id", "code"], errors="ignore")
    joined = joined[
        ["parcel_id", "code_cultu", "class_id", "class_name", "geometry"]
    ].sort_values("parcel_id", kind="stable")

    if joined["parcel_id"].duplicated().any():
        raise RuntimeError("Parcel IDs are not unique after the join.")
    if joined.crs is None:
        raise RuntimeError("The parcel layer has no CRS.")
    if not joined.geometry.is_valid.all():
        raise RuntimeError("Invalid parcel geometries found.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    parcel_path = OUTPUT / "belle_ile_2017_l2a_parcels.gpkg"
    joined.to_file(parcel_path, layer="parcels", driver="GPKG")
    joined.drop(columns="geometry").to_csv(
        OUTPUT / "belle_ile_2017_l2a_labels.csv", index=False
    )

    counts = (
        joined.groupby(["class_id", "class_name"], observed=True)
        .size()
        .rename("parcels")
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "source_geometry_count": int(len(geometry)),
        "source_index_count": int(len(index)),
        "matched_parcel_count": int(len(joined)),
        "crs": joined.crs.to_string(),
        "bounds": [float(value) for value in joined.total_bounds],
        "invalid_geometry_count": int((~joined.geometry.is_valid).sum()),
        "class_counts": counts,
        "parcel_file": str(parcel_path.resolve()),
    }
    report_path = OUTPUT / "PARCEL_PREPARATION.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
