"""Select external Lane B scenes using local SCL quality and target dates."""

from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.io import MemoryFile
import requests
from shapely.geometry import shape

from fetch_lane_b_v3_extended_bands import DATA_BBOX, data_api_params
from select_lane_b_scenes import aligned_bounds


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    PROJECT / "configs" / "lane_b_external_frh04_mainland_scl_selection.json"
)
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def query_candidates(
    bbox_wgs84: list[float], year: int
) -> tuple[list[dict], int | None]:
    query = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox_wgs84,
        "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        "limit": 500,
        "query": {"eo:cloud_cover": {"lt": 100}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    response = requests.post(STAC_SEARCH, json=query, timeout=120)
    response.raise_for_status()
    payload = response.json()
    features = payload.get("features", [])
    matched = payload.get("context", {}).get("matched")
    if matched is not None and matched > len(features):
        raise RuntimeError(
            f"STAC pagination required: received {len(features)} of {matched} items."
        )
    return features, matched


def local_scl_fraction(
    url: str,
    item_id: str,
    *,
    target_crs: str,
    valid_scl_classes: list[int],
) -> tuple[float, str, int]:
    params = data_api_params(
        item_id, ["SCL"], target_crs=target_crs, resampling="nearest"
    )
    last_error = None
    for attempt in range(1, 4):
        try:
            response = requests.get(url, params=params, timeout=300)
            response.raise_for_status()
            with MemoryFile(response.content) as memory:
                with memory.open() as source:
                    if source.count != 1:
                        raise RuntimeError("SCL request returned more than one band.")
                    scl = source.read(1)
            fraction = float(np.isin(scl, valid_scl_classes).mean())
            return fraction, response.url, len(response.content)
        except (requests.RequestException, RuntimeError) as error:
            last_error = error
            print(f"SCL attempt {attempt}/3 failed for {item_id}: {error}", flush=True)
    assert last_error is not None
    raise last_error


def select_monotonic_scenes(
    candidates: list[dict],
    targets: list[date],
    *,
    maximum_deviation_days: int,
    minimum_spacing_days: int,
    quality_cost_weight: float,
    date_cost_per_day: float,
) -> list[dict]:
    ordered = sorted(candidates, key=lambda item: (item["date"], item["item_id"]))
    count = len(ordered)
    target_count = len(targets)
    costs = np.full((target_count, count), np.inf, dtype=np.float64)
    for target_index, target in enumerate(targets):
        for candidate_index, candidate in enumerate(ordered):
            distance = abs((date.fromisoformat(candidate["date"]) - target).days)
            if distance <= maximum_deviation_days:
                costs[target_index, candidate_index] = (
                    quality_cost_weight * (1.0 - candidate["local_valid_fraction"])
                    + date_cost_per_day * distance
                )

    dynamic = np.full_like(costs, np.inf)
    previous = np.full((target_count, count), -1, dtype=np.int64)
    dynamic[0] = costs[0]
    candidate_dates = [date.fromisoformat(item["date"]) for item in ordered]
    for target_index in range(1, target_count):
        for candidate_index in range(count):
            if not np.isfinite(costs[target_index, candidate_index]):
                continue
            eligible = [
                prior
                for prior in range(candidate_index)
                if (candidate_dates[candidate_index] - candidate_dates[prior]).days
                >= minimum_spacing_days
                and np.isfinite(dynamic[target_index - 1, prior])
            ]
            if not eligible:
                continue
            best_prior = min(
                eligible,
                key=lambda prior: (
                    dynamic[target_index - 1, prior],
                    ordered[prior]["item_id"],
                ),
            )
            dynamic[target_index, candidate_index] = (
                dynamic[target_index - 1, best_prior]
                + costs[target_index, candidate_index]
            )
            previous[target_index, candidate_index] = best_prior
    finite = np.flatnonzero(np.isfinite(dynamic[-1]))
    if not len(finite):
        raise RuntimeError("No feasible chronological assignment for all target dates.")
    final_index = min(
        finite,
        key=lambda index: (dynamic[-1, index], ordered[index]["item_id"]),
    )
    selected_indices = [int(final_index)]
    for target_index in range(target_count - 1, 0, -1):
        final_index = int(previous[target_index, final_index])
        if final_index < 0:
            raise RuntimeError("Broken scene-selection backtrack.")
        selected_indices.append(final_index)
    selected_indices.reverse()
    selected = []
    for target, index in zip(targets, selected_indices):
        record = dict(ordered[index])
        record["target_date"] = target.isoformat()
        record["target_distance_days"] = abs(
            (date.fromisoformat(record["date"]) - target).days
        )
        record["selection_cost"] = float(
            quality_cost_weight * (1.0 - record["local_valid_fraction"])
            + date_cost_per_day * record["target_distance_days"]
        )
        selected.append(record)
    return selected


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parcels = gpd.read_file(project_path(config["parcels"]))
    if parcels.crs is None:
        raise ValueError("Parcel layer has no CRS.")
    projected = parcels.to_crs(config["source_grid_crs"])
    points_wgs84 = gpd.GeoSeries(
        projected.geometry.representative_point(), crs=config["source_grid_crs"]
    ).to_crs("EPSG:4326")
    parcels_wgs84 = parcels.to_crs("EPSG:4326")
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
    url = DATA_BBOX.format(
        left=left,
        bottom=bottom,
        right=right,
        top=top,
        width=width,
        height=height,
    )
    features, matched = query_candidates(
        parcels_wgs84.total_bounds.tolist(), int(config["year"])
    )
    minimum_covered = math.ceil(
        len(parcels) * float(config["minimum_coverage_fraction"])
    )
    candidates = []
    for feature in features:
        footprint = shape(feature["geometry"])
        covered = sum(footprint.covers(point) for point in points_wgs84)
        if covered < minimum_covered:
            continue
        item_id = feature["id"]
        fraction, request_url, response_bytes = local_scl_fraction(
            url,
            item_id,
            target_crs=config["source_grid_crs"],
            valid_scl_classes=config["valid_scl_classes"],
        )
        record = {
            "date": feature["properties"]["datetime"][:10],
            "datetime": feature["properties"]["datetime"],
            "item_id": item_id,
            "tile_cloud_cover_percent": float(
                feature["properties"]["eo:cloud_cover"]
            ),
            "covered_parcel_points": int(covered),
            "local_valid_fraction": fraction,
            "scl_request_url": request_url,
            "scl_response_bytes": response_bytes,
        }
        candidates.append(record)
        print(
            f"SCORE {record['date']} valid={fraction:.4f} "
            f"tile_cloud={record['tile_cloud_cover_percent']:.2f}",
            flush=True,
        )

    target_manifest_path = project_path(config["target_dates_manifest"])
    target_manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
    targets = [
        date.fromisoformat(item["date"])
        for item in target_manifest["items"]
    ]
    selected = select_monotonic_scenes(
        candidates,
        targets,
        maximum_deviation_days=int(config["maximum_date_deviation_days"]),
        minimum_spacing_days=int(config["minimum_scene_spacing_days"]),
        quality_cost_weight=float(config["quality_cost_weight"]),
        date_cost_per_day=float(config["date_cost_per_day"]),
    )
    scores = {
        "status": "completed",
        "version": config["version"],
        "study_id": config["study_id"],
        "stac_candidate_count": len(features),
        "stac_matched_count": matched,
        "coverage_eligible_candidate_count": len(candidates),
        "valid_scl_classes": config["valid_scl_classes"],
        "candidates": candidates,
    }
    scores_path = project_path(config["candidate_scores_output"])
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "status": "selected",
        "version": config["version"],
        "study_id": config["study_id"],
        "selection_config": str(config_path),
        "selection_method": (
            "minimum-cost monotonic assignment balancing local SCL valid fraction "
            "and distance from locked target dates"
        ),
        "target_dates_manifest": str(target_manifest_path.resolve()),
        "source_collection": "sentinel-2-l2a",
        "stac_api": STAC_SEARCH,
        "year": int(config["year"]),
        "source_grid_crs": config["source_grid_crs"],
        "bbox_projected": list(bounds),
        "resolution_metres": resolution,
        "width": width,
        "height": height,
        "selected_item_count": len(selected),
        "source_parcel_count": int(len(parcels)),
        "minimum_coverage_fraction": config["minimum_coverage_fraction"],
        "valid_scl_classes": config["valid_scl_classes"],
        "maximum_date_deviation_days": config["maximum_date_deviation_days"],
        "minimum_scene_spacing_days": config["minimum_scene_spacing_days"],
        "quality_cost_weight": config["quality_cost_weight"],
        "date_cost_per_day": config["date_cost_per_day"],
        "candidate_scores": str(scores_path.resolve()),
        "items": selected,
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
