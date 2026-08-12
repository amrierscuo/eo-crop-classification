"""Build a cloud-masked 2017 Sentinel-2 time series for Lane B v2.

Scenes are selected automatically from the Planetary Computer STAC catalog:
tile cloud cover below a declared threshold and a footprint covering every
Belle-Ile parcel representative point.  The Data API returns B02/B03/B04/B08
and SCL on the native 10 m UTM grid.  SCL is then applied locally and only the
four cloud-masked reflectance bands are archived.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from contextlib import nullcontext

import geopandas as gpd
import numpy as np
import rasterio
import requests
from shapely.geometry import shape


PROJECT = Path(__file__).resolve().parents[1]
V1_DATA = PROJECT / "data" / "lane_b_pilot"
ROOT = PROJECT / "data" / "lane_b_v2"
RASTERS = ROOT / "source" / "sentinel2_l2a_masked"
SHAPEFILE = V1_DATA / "source" / "breizhcrops" / "2017" / "belle-ile.shp"
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_ITEM = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/collections/"
    "sentinel-2-l2a/items/{item_id}"
)
DATA_BBOX = (
    "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/"
    "{left},{bottom},{right},{top}/{width}x{height}.tif"
)
REFLECTANCE_BANDS = ["B02", "B03", "B04", "B08"]
REQUEST_ASSETS = REFLECTANCE_BANDS + ["SCL"]
VALID_SCL_CLASSES = [4, 5, 6, 7]
CLOUD_COVER_LIMIT = 20.0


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


def query_items(parcels: gpd.GeoDataFrame) -> tuple[list[dict], int]:
    parcels_wgs84 = parcels.to_crs("EPSG:4326")
    points = gpd.GeoSeries(
        parcels.to_crs("EPSG:32630").geometry.representative_point(),
        crs="EPSG:32630",
    ).to_crs("EPSG:4326")
    query = {
        "collections": ["sentinel-2-l2a"],
        "bbox": parcels_wgs84.total_bounds.tolist(),
        "datetime": "2017-01-01T00:00:00Z/2017-12-31T23:59:59Z",
        "limit": 100,
        "query": {"eo:cloud_cover": {"lt": CLOUD_COVER_LIMIT}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    response = requests.post(STAC_SEARCH, json=query, timeout=120)
    response.raise_for_status()
    features = response.json().get("features", [])
    selected = []
    dates = set()
    for item in features:
        footprint = shape(item["geometry"])
        covered = sum(footprint.covers(point) for point in points)
        if covered != len(points):
            continue
        date = item["properties"]["datetime"][:10]
        if date in dates:
            raise RuntimeError(f"Multiple full-coverage items selected for {date}")
        dates.add(date)
        item["lane_b:covered_parcel_points"] = covered
        selected.append(item)
    if len(selected) < 4:
        raise RuntimeError(f"Only {len(selected)} full-coverage scenes were selected.")
    return selected, len(features)


def download_to(url: str, params: list[tuple[str, str]], target: Path) -> str:
    last_error = None
    for attempt in range(1, 4):
        try:
            with requests.get(url, params=params, stream=True, timeout=300) as response:
                response.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                return response.url
        except requests.RequestException as error:
            last_error = error
            print(f"download attempt {attempt}/3 failed: {error}", flush=True)
    assert last_error is not None
    raise last_error


def mask_raster(raw_path: Path, output_path: Path, item_id: str) -> dict:
    with rasterio.open(raw_path) as source:
        if source.count != len(REQUEST_ASSETS):
            raise RuntimeError(f"Expected five bands in {raw_path}, got {source.count}")
        reflectance = source.read([1, 2, 3, 4])
        scl = source.read(5)
        valid = np.isin(scl, VALID_SCL_CLASSES)
        valid &= np.all(reflectance > 0, axis=0)
        masked = np.where(valid[np.newaxis, :, :], reflectance, 0).astype(
            np.uint16, copy=False
        )
        profile = source.profile.copy()
        profile.update(
            count=4,
            dtype="uint16",
            nodata=0,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
            predictor=2,
            interleave="band",
        )
        crs = source.crs
        transform = source.transform

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as destination:
        destination.write(masked)
        for band_index, band_name in enumerate(REFLECTANCE_BANDS, start=1):
            destination.set_band_description(band_index, band_name)
        destination.update_tags(
            STAC_ITEM_ID=item_id,
            SCL_VALID_CLASSES=",".join(str(value) for value in VALID_SCL_CLASSES),
            CLOUD_MASK="SCL classes outside the valid list set to nodata=0",
        )

    with rasterio.open(output_path) as check:
        if check.crs != crs or check.transform != transform or check.count != 4:
            raise RuntimeError(f"Validation failed for {output_path}")
        valid_pixel_fraction = float((check.dataset_mask() > 0).mean())
    return {
        "valid_pixel_fraction_bbox": valid_pixel_fraction,
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
    }


def main() -> None:
    parcels = gpd.read_file(SHAPEFILE)
    items, candidate_count = query_items(parcels)
    left, bottom, right, top = aligned_utm_bounds(parcels)
    width = (right - left) // 10
    height = (top - bottom) // 10
    RASTERS.mkdir(parents=True, exist_ok=True)

    manifest = {
        "version": "lane_b_v2_cloud_masked_timeseries",
        "source_collection": "sentinel-2-l2a",
        "stac_api": STAC_SEARCH,
        "data_api": "https://planetarycomputer.microsoft.com/api/data/v1/",
        "query_datetime": "2017-01-01/2017-12-31",
        "tile_cloud_cover_limit_percent": CLOUD_COVER_LIMIT,
        "candidate_item_count": candidate_count,
        "selected_item_count": len(items),
        "request_assets": REQUEST_ASSETS,
        "output_bands": REFLECTANCE_BANDS,
        "valid_scl_classes": VALID_SCL_CLASSES,
        "bbox_epsg32630": [left, bottom, right, top],
        "resolution_metres": 10,
        "width": width,
        "height": height,
        "download_resampling": "nearest",
        "radiometry": "unscaled L2A surface-reflectance digital numbers",
        "items": [],
    }

    temp_parent = PROJECT.parents[1] / "work"
    temp_parent.mkdir(parents=True, exist_ok=True)
    fixed_temp = temp_parent / "lane_b_v2_raw_cache"
    fixed_temp.mkdir(parents=True, exist_ok=True)
    with nullcontext(str(fixed_temp)) as temp_dir:
        temporary = Path(temp_dir)
        for item in items:
            item_id = item["id"]
            date = item["properties"]["datetime"][:10]
            print(f"FETCH {date} {item_id}", flush=True)
            full_item = requests.get(STAC_ITEM.format(item_id=item_id), timeout=120)
            full_item.raise_for_status()
            item_json = RASTERS / f"{date}_{item_id}.stac-item.json"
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
            ] + [("assets", asset) for asset in REQUEST_ASSETS]
            raw_path = temporary / f"{date}_raw.tif"
            request_url = download_to(url, params, raw_path)
            output_path = RASTERS / f"{date}_S2_L2A_cloudmasked_B02_B03_B04_B08.tif"
            statistics = mask_raster(raw_path, output_path, item_id)
            manifest["items"].append(
                {
                    "date": date,
                    "item_id": item_id,
                    "datetime": item["properties"]["datetime"],
                    "tile_cloud_cover_percent": item["properties"]["eo:cloud_cover"],
                    "covered_parcel_points": item[
                        "lane_b:covered_parcel_points"
                    ],
                    "raster": output_path.name,
                    "stac_item": item_json.name,
                    "request_url": request_url,
                    **statistics,
                }
            )
            print(
                f"DONE {date} bytes={statistics['bytes']} "
                f"valid={statistics['valid_pixel_fraction_bbox']:.4f}",
                flush=True,
            )

    manifest_path = RASTERS / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
