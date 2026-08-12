"""Select one deterministic full-coverage Sentinel-2 scene per date window."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import shape


PROJECT = Path(__file__).resolve().parents[1]
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def aligned_bounds(
    parcels: gpd.GeoDataFrame,
    target_crs: str,
    resolution_metres: float,
    padding_metres: float,
) -> tuple[float, float, float, float]:
    if resolution_metres <= 0 or padding_metres < 0:
        raise ValueError("Resolution must be positive and padding non-negative.")
    bounds = parcels.to_crs(target_crs).total_bounds
    return (
        math.floor((bounds[0] - padding_metres) / resolution_metres)
        * resolution_metres,
        math.floor((bounds[1] - padding_metres) / resolution_metres)
        * resolution_metres,
        math.ceil((bounds[2] + padding_metres) / resolution_metres)
        * resolution_metres,
        math.ceil((bounds[3] + padding_metres) / resolution_metres)
        * resolution_metres,
    )


def parse_window(year: int, window: dict) -> tuple[datetime, datetime]:
    start = datetime.fromisoformat(f"{year}-{window['start']}T00:00:00+00:00")
    end = datetime.fromisoformat(f"{year}-{window['end']}T23:59:59+00:00")
    if end < start:
        raise ValueError(f"Date window crosses year or is reversed: {window}")
    return start, end


def select_item(
    features: list[dict],
    parcel_points_wgs84: gpd.GeoSeries,
    midpoint: datetime,
    minimum_coverage_fraction: float = 1.0,
) -> dict:
    if not 0 < minimum_coverage_fraction <= 1:
        raise ValueError("minimum_coverage_fraction must be in (0, 1].")
    eligible = []
    maximum_covered = 0
    minimum_covered = math.ceil(
        len(parcel_points_wgs84) * minimum_coverage_fraction
    )
    for item in features:
        footprint = shape(item["geometry"])
        covered = sum(footprint.covers(point) for point in parcel_points_wgs84)
        maximum_covered = max(maximum_covered, covered)
        if covered < minimum_covered:
            continue
        timestamp = datetime.fromisoformat(
            item["properties"]["datetime"].replace("Z", "+00:00")
        )
        cloud = float(item["properties"]["eo:cloud_cover"])
        eligible.append(
            (
                cloud,
                abs((timestamp - midpoint).total_seconds()),
                timestamp,
                item["id"],
                covered,
                item,
            )
        )
    if not eligible:
        raise RuntimeError(
            "No full-coverage scene satisfies this date window: "
            f"candidates={len(features)}, maximum_covered="
            f"{maximum_covered}/{len(parcel_points_wgs84)}, required="
            f"{minimum_covered}."
        )
    *_, covered, selected = min(eligible, key=lambda record: record[:4])
    result = selected.copy()
    result["lane_b:covered_parcel_points"] = covered
    return result


def query_window(
    bbox_wgs84: list[float],
    start: datetime,
    end: datetime,
    cloud_cover_limit_percent: float,
) -> list[dict]:
    query = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox_wgs84,
        "datetime": f"{start.isoformat().replace('+00:00', 'Z')}/"
        f"{end.isoformat().replace('+00:00', 'Z')}",
        "limit": 100,
        "query": {"eo:cloud_cover": {"lt": cloud_cover_limit_percent}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    response = requests.post(STAC_SEARCH, json=query, timeout=120)
    response.raise_for_status()
    return response.json().get("features", [])


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parcels = gpd.read_file(project_path(config["parcels"]))
    parcels_wgs84 = parcels.to_crs("EPSG:4326")
    parcels_projected = parcels.to_crs(config["source_grid_crs"])
    points_wgs84 = gpd.GeoSeries(
        parcels_projected.geometry.representative_point(),
        crs=config["source_grid_crs"],
    ).to_crs("EPSG:4326")
    resolution = float(config["resolution_metres"])
    bounds = aligned_bounds(
        parcels,
        config["source_grid_crs"],
        resolution,
        float(config["padding_metres"]),
    )
    left, bottom, right, top = bounds
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    year = int(config["year"])
    selected_items = []
    selected_full_items = []
    used_ids = set()
    minimum_coverage_fraction = float(config.get("minimum_coverage_fraction", 1.0))
    for window in config["date_windows"]:
        start, end = parse_window(year, window)
        midpoint = start + (end - start) / 2
        candidates = query_window(
            parcels_wgs84.total_bounds.tolist(),
            start,
            end,
            float(config["tile_cloud_cover_limit_percent"]),
        )
        print(
            f"WINDOW {window['name']} {start.date()}..{end.date()} "
            f"candidates={len(candidates)}",
            flush=True,
        )
        try:
            selected = select_item(
                candidates,
                points_wgs84,
                midpoint,
                minimum_coverage_fraction,
            )
        except RuntimeError as error:
            raise RuntimeError(f"Window {window['name']}: {error}") from error
        if selected["id"] in used_ids:
            raise RuntimeError("A scene was selected for more than one date window.")
        used_ids.add(selected["id"])
        selected_full_items.append(selected)
        selected_items.append(
            {
                "window": window,
                "date": selected["properties"]["datetime"][:10],
                "datetime": selected["properties"]["datetime"],
                "item_id": selected["id"],
                "tile_cloud_cover_percent": selected["properties"]["eo:cloud_cover"],
                "covered_parcel_points": selected[
                    "lane_b:covered_parcel_points"
                ],
            }
        )

    common_coverage = np.ones(len(parcels), dtype=bool)
    for selected in selected_full_items:
        footprint = shape(selected["geometry"])
        common_coverage &= np.asarray(
            [footprint.covers(point) for point in points_wgs84], dtype=bool
        )
    filtered_parcels = parcels.loc[common_coverage].copy()
    if len(filtered_parcels) < math.ceil(len(parcels) * minimum_coverage_fraction):
        raise RuntimeError(
            "Common footprint intersection is smaller than the declared minimum."
        )
    excluded_ids = []
    id_column = config.get("id_column")
    if id_column:
        excluded_ids = [
            value.item() if hasattr(value, "item") else value
            for value in parcels.loc[~common_coverage, id_column].tolist()
        ]
    filtered_output = config.get("coverage_filtered_parcels")
    if filtered_output:
        filtered_path = project_path(filtered_output)
        filtered_path.parent.mkdir(parents=True, exist_ok=True)
        filtered_parcels.to_file(filtered_path, layer="parcels", driver="GPKG")
    else:
        filtered_path = project_path(config["parcels"])

    bounds = aligned_bounds(
        filtered_parcels,
        config["source_grid_crs"],
        resolution,
        float(config["padding_metres"]),
    )
    left, bottom, right, top = bounds
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    manifest = {
        "version": "lane_b_locked_scene_selection_v1",
        "status": "selected",
        "study_id": config["study_id"],
        "selection_config": str(config_path),
        "source_collection": "sentinel-2-l2a",
        "stac_api": STAC_SEARCH,
        "year": year,
        "tile_cloud_cover_limit_percent": config[
            "tile_cloud_cover_limit_percent"
        ],
        "minimum_scene_coverage_fraction": minimum_coverage_fraction,
        "source_parcel_count": int(len(parcels)),
        "common_coverage_parcel_count": int(len(filtered_parcels)),
        "common_coverage_excluded_parcel_ids": excluded_ids,
        "coverage_filtered_parcels": str(filtered_path.resolve()),
        "source_grid_crs": config["source_grid_crs"],
        "bbox_projected": list(bounds),
        "resolution_metres": resolution,
        "width": width,
        "height": height,
        "selected_item_count": len(selected_items),
        "items": selected_items,
    }
    output = project_path(config["selection_output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
