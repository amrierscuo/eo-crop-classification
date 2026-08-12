"""Fetch small, georeferenced Sentinel-2 L2A crops for the Lane B pilot.

The source collection is Microsoft Planetary Computer's Sentinel-2 L2A
catalog.  The Data API performs a spatial crop only; all four output bands
remain unscaled surface-reflectance digital numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import geopandas as gpd
import requests
import rasterio
from shapely.geometry import shape


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "lane_b_pilot"
SOURCE = ROOT / "source"
RASTERS = SOURCE / "sentinel2_l2a"
SHAPEFILE = SOURCE / "breizhcrops" / "2017" / "belle-ile.shp"
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_ITEM = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/collections/"
    "sentinel-2-l2a/items/{item_id}"
)
DATA_BBOX = (
    "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/"
    "{left},{bottom},{right},{top}/{width}x{height}.tif"
)
BANDS = ["B02", "B03", "B04", "B08"]
DATES = ["2017-04-12", "2017-07-16", "2017-10-14"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_utm_bounds(gdf: gpd.GeoDataFrame) -> tuple[int, int, int, int]:
    bounds = gdf.to_crs("EPSG:32630").total_bounds
    return (
        math.floor((bounds[0] - 100.0) / 10.0) * 10,
        math.floor((bounds[1] - 100.0) / 10.0) * 10,
        math.ceil((bounds[2] + 100.0) / 10.0) * 10,
        math.ceil((bounds[3] + 100.0) / 10.0) * 10,
    )


def query_items(bbox_wgs84: list[float], parcel_points_wgs84) -> list[dict]:
    query = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox_wgs84,
        "datetime": "2017-04-01T00:00:00Z/2017-10-31T23:59:59Z",
        "limit": 100,
        "query": {"eo:cloud_cover": {"lt": 10}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    response = requests.post(STAC_SEARCH, json=query, timeout=120)
    response.raise_for_status()
    features = response.json().get("features", [])
    by_date = {item["properties"]["datetime"][:10]: item for item in features}
    missing = [date for date in DATES if date not in by_date]
    if missing:
        raise RuntimeError(f"No selected Sentinel-2 scene for dates: {missing}")
    selected = [by_date[date] for date in DATES]
    for item in selected:
        footprint = shape(item["geometry"])
        covered = sum(footprint.covers(point) for point in parcel_points_wgs84)
        if covered != len(parcel_points_wgs84):
            raise RuntimeError(
                f"Scene {item['id']} covers {covered}/{len(parcel_points_wgs84)} "
                "parcel representative points."
            )
        item["lane_b:covered_parcel_points"] = covered
    return selected


def download(response: requests.Response, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                handle.write(chunk)


def main() -> None:
    RASTERS.mkdir(parents=True, exist_ok=True)
    parcels = gpd.read_file(SHAPEFILE)
    bounds_wgs84 = parcels.to_crs("EPSG:4326").total_bounds.tolist()
    projected_points = parcels.to_crs("EPSG:32630").geometry.representative_point()
    parcel_points_wgs84 = gpd.GeoSeries(
        projected_points, crs="EPSG:32630"
    ).to_crs("EPSG:4326")
    left, bottom, right, top = aligned_utm_bounds(parcels)
    width = (right - left) // 10
    height = (top - bottom) // 10
    items = query_items(bounds_wgs84, parcel_points_wgs84)

    manifest = {
        "source_collection": "sentinel-2-l2a",
        "stac_api": STAC_SEARCH,
        "data_api": "https://planetarycomputer.microsoft.com/api/data/v1/",
        "bands": BANDS,
        "bbox_wgs84": bounds_wgs84,
        "bbox_epsg32630": [left, bottom, right, top],
        "resolution_metres": 10,
        "width": width,
        "height": height,
        "download_resampling": "nearest",
        "radiometry": "unscaled L2A surface-reflectance digital numbers",
        "items": [],
    }

    for item in items:
        item_id = item["id"]
        date = item["properties"]["datetime"][:10]
        item_json = RASTERS / f"{date}_{item_id}.stac-item.json"
        full_item = requests.get(STAC_ITEM.format(item_id=item_id), timeout=120)
        full_item.raise_for_status()
        item_json.write_text(
            json.dumps(full_item.json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        url = DATA_BBOX.format(
            left=left,
            bottom=bottom,
            right=right,
            top=top,
            width=width,
            height=height,
        )
        params = [
            ("collection", "sentinel-2-l2a"),
            ("item", item_id),
            ("coord_crs", "EPSG:32630"),
            ("dst_crs", "EPSG:32630"),
            ("asset_as_band", "true"),
            ("return_mask", "false"),
            ("resampling", "nearest"),
            ("reproject", "nearest"),
        ] + [("assets", band) for band in BANDS]
        response = requests.get(url, params=params, stream=True, timeout=300)
        response.raise_for_status()
        raster_path = RASTERS / f"{date}_S2_L2A_B02_B03_B04_B08.tif"
        download(response, raster_path)

        # Sentinel-2 L2A uses zero outside the valid data footprint.  The
        # server crop does not propagate that value as GeoTIFF nodata, so set
        # it explicitly before reprojection and record the asset-band order.
        with rasterio.open(raster_path, "r+") as dataset:
            dataset.nodata = 0
            for band_index, band_name in enumerate(BANDS, start=1):
                dataset.set_band_description(band_index, band_name)

        with rasterio.open(raster_path) as dataset:
            if dataset.crs.to_epsg() != 32630:
                raise RuntimeError(f"Unexpected CRS for {raster_path}: {dataset.crs}")
            if dataset.count != len(BANDS):
                raise RuntimeError(
                    f"Unexpected band count for {raster_path}: {dataset.count}"
                )
            if dataset.width != width or dataset.height != height:
                raise RuntimeError(
                    f"Unexpected dimensions for {raster_path}: "
                    f"{dataset.width}x{dataset.height}"
                )
            actual_resolution = tuple(float(abs(value)) for value in dataset.res)
            if actual_resolution != (10.0, 10.0):
                raise RuntimeError(
                    f"Unexpected resolution for {raster_path}: {actual_resolution}"
                )
            valid_fraction = float((dataset.dataset_mask() > 0).mean())
            dtypes = list(dataset.dtypes)

        manifest["items"].append(
            {
                "date": date,
                "item_id": item_id,
                "datetime": item["properties"]["datetime"],
                "tile_cloud_cover_percent": item["properties"]["eo:cloud_cover"],
                "covered_parcel_points": item["lane_b:covered_parcel_points"],
                "raster": raster_path.name,
                "stac_item": item_json.name,
                "bytes": raster_path.stat().st_size,
                "sha256": sha256(raster_path),
                "dtypes": dtypes,
                "valid_fraction": valid_fraction,
                "request_url": response.url,
            }
        )
        print(
            f"{date}\t{raster_path.stat().st_size}\t"
            f"{manifest['items'][-1]['sha256']}"
        )

    manifest_path = RASTERS / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
