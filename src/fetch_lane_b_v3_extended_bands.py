"""Fetch the locked Lane B scenes with red-edge and SWIR bands.

No scene is reselected: item IDs, dates, bbox and grid dimensions come from a
previously archived source-item manifest. Native 10 m reflectance, native 20 m
reflectance and SCL are requested separately so their resampling rules remain
explicit. The final 10 m stack is cloud-masked locally and hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
import requests


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "lane_b_v3_extended_bands.json"
DATA_BBOX = (
    "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/"
    "{left},{bottom},{right},{top}/{width}x{height}.tif"
)
STAC_ITEM = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/collections/"
    "sentinel-2-l2a/items/{item_id}"
)


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_api_params(
    item_id: str,
    assets: Iterable[str],
    *,
    target_crs: str,
    resampling: str,
) -> list[tuple[str, str]]:
    return [
        ("collection", "sentinel-2-l2a"),
        ("item", item_id),
        ("coord_crs", target_crs),
        ("dst_crs", target_crs),
        ("asset_as_band", "true"),
        ("return_mask", "false"),
        ("resampling", resampling),
        ("reproject", resampling),
    ] + [("assets", asset) for asset in assets]


def download_to(
    url: str, params: list[tuple[str, str]], target: Path
) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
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


def mask_and_stack(
    band_arrays: dict[str, np.ndarray],
    scl: np.ndarray,
    output_band_order: list[str],
    valid_scl_classes: list[int],
) -> np.ndarray:
    missing = sorted(set(output_band_order) - set(band_arrays))
    if missing:
        raise ValueError(f"Missing reflectance arrays: {missing}")
    shapes = {np.asarray(band_arrays[name]).shape for name in output_band_order}
    shapes.add(np.asarray(scl).shape)
    if len(shapes) != 1:
        raise ValueError(f"Band and SCL shapes disagree: {sorted(shapes)}")
    reflectance = np.stack(
        [np.asarray(band_arrays[name]) for name in output_band_order]
    )
    reflectance = np.rint(np.clip(reflectance, 0, 65535)).astype(np.uint16)
    valid = np.isin(scl, valid_scl_classes)
    valid &= np.all(reflectance > 0, axis=0)
    return np.where(valid[np.newaxis, :, :], reflectance, 0).astype(
        np.uint16, copy=False
    )


def read_group(path: Path, names: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    with rasterio.open(path) as source:
        if source.count != len(names):
            raise RuntimeError(
                f"Expected {len(names)} bands in {path}, got {source.count}."
            )
        arrays = {
            name: source.read(index)
            for index, name in enumerate(names, start=1)
        }
        metadata = {
            "crs": source.crs,
            "transform": source.transform,
            "width": source.width,
            "height": source.height,
            "profile": source.profile.copy(),
        }
    return arrays, metadata


def assert_aligned(reference: dict, alternative: dict, name: str) -> None:
    fields = ("crs", "transform", "width", "height")
    mismatches = [field for field in fields if reference[field] != alternative[field]]
    if mismatches:
        raise RuntimeError(f"Grid mismatch for {name}: {mismatches}")


def build_output(
    native_10m_path: Path,
    native_20m_path: Path,
    scl_path: Path,
    output_path: Path,
    *,
    item_id: str,
    config: dict,
) -> dict:
    arrays_10m, metadata = read_group(native_10m_path, config["native_10m_bands"])
    arrays_20m, metadata_20m = read_group(
        native_20m_path, config["native_20m_bands"]
    )
    assert_aligned(metadata, metadata_20m, "20 m reflectance request")
    with rasterio.open(scl_path) as source:
        if source.count != 1:
            raise RuntimeError(f"Expected one SCL band in {scl_path}.")
        scl = source.read(1)
        scl_metadata = {
            "crs": source.crs,
            "transform": source.transform,
            "width": source.width,
            "height": source.height,
        }
    assert_aligned(metadata, scl_metadata, "SCL request")
    stack = mask_and_stack(
        {**arrays_10m, **arrays_20m},
        scl,
        config["output_band_order"],
        config["valid_scl_classes"],
    )
    profile = metadata["profile"]
    profile.update(
        count=len(config["output_band_order"]),
        dtype="uint16",
        nodata=0,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=2,
        interleave="band",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as destination:
        destination.write(stack)
        for index, band in enumerate(config["output_band_order"], start=1):
            destination.set_band_description(index, band)
        destination.update_tags(
            STAC_ITEM_ID=item_id,
            SCL_VALID_CLASSES=",".join(map(str, config["valid_scl_classes"])),
            NATIVE_10M_RESAMPLING=config["native_10m_resampling"],
            NATIVE_20M_TO_10M_RESAMPLING=config[
                "native_20m_to_10m_resampling"
            ],
            SCL_RESAMPLING=config["scl_resampling"],
        )
    with rasterio.open(output_path) as check:
        if check.count != len(config["output_band_order"]):
            raise RuntimeError(f"Output validation failed: {output_path}")
        valid_fraction = float((check.dataset_mask() > 0).mean())
    return {
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
        "valid_pixel_fraction_bbox": valid_fraction,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_manifest_path = project_path(config["source_item_manifest"])
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_crs = source.get("source_grid_crs", "EPSG:32630")
    if source_crs != config["source_grid_crs"]:
        raise ValueError(
            f"Configured source CRS {config['source_grid_crs']} differs from "
            f"item manifest {source_crs}."
        )
    if float(source["resolution_metres"]) != float(config["resolution_metres"]):
        raise ValueError("Configured resolution differs from the item manifest.")
    output_directory = project_path(config["output_raster_directory"])
    raw_cache = project_path(config["raw_cache_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    raw_cache.mkdir(parents=True, exist_ok=True)

    projected_bbox = source.get("bbox_projected", source.get("bbox_epsg32630"))
    if projected_bbox is None:
        raise ValueError("Source item manifest has no projected bbox.")
    left, bottom, right, top = projected_bbox
    width, height = int(source["width"]), int(source["height"])
    url = DATA_BBOX.format(
        left=left,
        bottom=bottom,
        right=right,
        top=top,
        width=width,
        height=height,
    )
    manifest = {
        "version": config["version"],
        "study_id": config["study_id"],
        "source_item_manifest": str(source_manifest_path.resolve()),
        "source_item_manifest_sha256": sha256(source_manifest_path),
        "source_collection": "sentinel-2-l2a",
        "bbox_projected": projected_bbox,
        "source_grid_crs": source_crs,
        "resolution_metres": config["resolution_metres"],
        "width": width,
        "height": height,
        "output_bands": config["output_band_order"],
        "valid_scl_classes": config["valid_scl_classes"],
        "resampling": {
            "native_10m": config["native_10m_resampling"],
            "native_20m_to_10m": config["native_20m_to_10m_resampling"],
            "scl": config["scl_resampling"],
        },
        "radiometry": "unscaled L2A surface-reflectance digital numbers",
        "items": [],
    }
    for item in source["items"]:
        date, item_id = item["date"], item["item_id"]
        raw_paths = {
            "native_10m": raw_cache / f"{date}_native10.tif",
            "native_20m": raw_cache / f"{date}_native20_to10.tif",
            "scl": raw_cache / f"{date}_scl.tif",
        }
        request_urls = {}
        try:
            request_urls["native_10m"] = download_to(
                url,
                data_api_params(
                    item_id,
                    config["native_10m_bands"],
                    target_crs=config["source_grid_crs"],
                    resampling=config["native_10m_resampling"],
                ),
                raw_paths["native_10m"],
            )
            request_urls["native_20m"] = download_to(
                url,
                data_api_params(
                    item_id,
                    config["native_20m_bands"],
                    target_crs=config["source_grid_crs"],
                    resampling=config["native_20m_to_10m_resampling"],
                ),
                raw_paths["native_20m"],
            )
            request_urls["scl"] = download_to(
                url,
                data_api_params(
                    item_id,
                    ["SCL"],
                    target_crs=config["source_grid_crs"],
                    resampling=config["scl_resampling"],
                ),
                raw_paths["scl"],
            )
            stac_response = requests.get(STAC_ITEM.format(item_id=item_id), timeout=120)
            stac_response.raise_for_status()
            stac_path = output_directory / f"{date}_{item_id}.stac-item.json"
            stac_path.write_text(
                json.dumps(stac_response.json(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            output_path = output_directory / f"{date}_S2_L2A_extended_cloudmasked.tif"
            statistics = build_output(
                raw_paths["native_10m"],
                raw_paths["native_20m"],
                raw_paths["scl"],
                output_path,
                item_id=item_id,
                config=config,
            )
            manifest["items"].append(
                {
                    "date": date,
                    "datetime": item["datetime"],
                    "item_id": item_id,
                    "raster": output_path.name,
                    "stac_item": stac_path.name,
                    "request_urls": request_urls,
                    **statistics,
                }
            )
            print(f"DONE {date} {statistics['bytes']} bytes", flush=True)
        finally:
            for raw_path in raw_paths.values():
                if raw_path.is_file():
                    raw_path.unlink()

    manifest_path = output_directory / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
