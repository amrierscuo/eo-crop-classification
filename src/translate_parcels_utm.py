"""Translate parcel geometries rigidly in a declared metric CRS.

The script implements Lane A only. It never opens or recomputes raster data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _union(geometries: Any) -> Any:
    """Support both modern and older GeoPandas/Shapely releases."""
    if hasattr(geometries, "union_all"):
        return geometries.union_all()
    return geometries.unary_union


def translate_parcels(
    source: str | Path,
    output: str | Path,
    *,
    target_lon: float,
    target_lat: float,
    target_crs: str = "EPSG:32632",
    source_crs: str | None = None,
    id_column: str | None = None,
    tolerance_m: float = 1e-3,
) -> dict[str, Any]:
    """Re-express parcels in target_crs, apply one offset, and validate it."""
    import geopandas as gpd
    import numpy as np
    from shapely.affinity import translate
    from shapely.geometry import Point

    source = Path(source)
    output = Path(output)
    gdf = gpd.read_file(source)
    if gdf.empty:
        raise ValueError("The source parcel file is empty.")
    if gdf.crs is None:
        if source_crs is None:
            raise ValueError(
                "Source parcels have no CRS. Supply --source-crs explicitly."
            )
        gdf = gdf.set_crs(source_crs, allow_override=False)
    elif source_crs is not None and str(gdf.crs) != str(source_crs):
        raise ValueError(
            f"Declared source CRS {source_crs} does not match file CRS {gdf.crs}."
        )

    if id_column and id_column not in gdf.columns:
        raise ValueError(f"Missing parcel identifier column: {id_column}")
    if id_column and gdf[id_column].duplicated().any():
        raise ValueError(f"Parcel identifier column is not unique: {id_column}")

    projected = gdf.to_crs(target_crs)
    invalid_before = int((~projected.geometry.is_valid).sum())
    if invalid_before:
        raise ValueError(f"{invalid_before} invalid geometries before translation.")

    source_union = _union(projected.geometry)
    source_centroid = source_union.centroid
    target_anchor = gpd.GeoSeries(
        [Point(target_lon, target_lat)], crs="EPSG:4326"
    ).to_crs(target_crs).iloc[0]
    dx = float(target_anchor.x - source_centroid.x)
    dy = float(target_anchor.y - source_centroid.y)

    translated = projected.copy()
    translated.geometry = projected.geometry.apply(
        lambda geometry: translate(geometry, xoff=dx, yoff=dy)
    )

    translated_union = _union(translated.geometry)
    translated_centroid = translated_union.centroid
    centroid_error_m = float(
        np.hypot(
            translated_centroid.x - target_anchor.x,
            translated_centroid.y - target_anchor.y,
        )
    )

    original_areas = projected.geometry.area.to_numpy(dtype=np.float64)
    translated_areas = translated.geometry.area.to_numpy(dtype=np.float64)
    denominator = np.maximum(np.abs(original_areas), np.finfo(np.float64).eps)
    relative_area_error = np.abs(translated_areas - original_areas) / denominator
    invalid_after = int((~translated.geometry.is_valid).sum())

    original_centroids = projected.geometry.centroid
    shifted_centroids = translated.geometry.centroid
    observed_dx = shifted_centroids.x.to_numpy() - original_centroids.x.to_numpy()
    observed_dy = shifted_centroids.y.to_numpy() - original_centroids.y.to_numpy()
    max_offset_error_m = float(
        np.max(np.hypot(observed_dx - dx, observed_dy - dy))
    )

    if centroid_error_m > tolerance_m:
        raise RuntimeError(
            f"Centroid alignment error {centroid_error_m:.6g} m exceeds "
            f"{tolerance_m:.6g} m."
        )
    if max_offset_error_m > tolerance_m:
        raise RuntimeError(
            f"Offset consistency error {max_offset_error_m:.6g} m exceeds "
            f"{tolerance_m:.6g} m."
        )
    if invalid_after:
        raise RuntimeError(f"{invalid_after} invalid geometries after translation.")

    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    if suffix == ".gpkg":
        translated.to_file(output, layer="translated_parcels", driver="GPKG")
    elif suffix in {".geojson", ".json"}:
        translated.to_file(output, driver="GeoJSON")
    else:
        translated.to_file(output)

    report = {
        "lane": "A_coordinate_only",
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "source_crs": str(gdf.crs),
        "target_crs": str(translated.crs),
        "target_lon": target_lon,
        "target_lat": target_lat,
        "parcel_count": int(len(translated)),
        "id_column": id_column,
        "translation_dx_m": dx,
        "translation_dy_m": dy,
        "centroid_error_m": centroid_error_m,
        "max_offset_error_m": max_offset_error_m,
        "max_relative_area_error": float(np.max(relative_area_error)),
        "invalid_before": invalid_before,
        "invalid_after": invalid_after,
        "features_touched": False,
        "rasters_touched": False,
    }
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-express parcel polygons in a target UTM CRS and translate them "
            "rigidly to a geographic anchor. No raster is read."
        )
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-lon", type=float, default=9.035858)
    parser.add_argument("--target-lat", type=float, default=39.385763)
    parser.add_argument("--target-crs", default="EPSG:32632")
    parser.add_argument("--source-crs")
    parser.add_argument("--id-column")
    parser.add_argument("--tolerance-m", type=float, default=1e-3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = translate_parcels(
        args.source,
        args.output,
        target_lon=args.target_lon,
        target_lat=args.target_lat,
        target_crs=args.target_crs,
        source_crs=args.source_crs,
        id_column=args.id_column,
        tolerance_m=args.tolerance_m,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
