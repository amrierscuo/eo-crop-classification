"""Reproject rasters to one fixed grid and recompute parcel means.

This is the empirical Lane B implementation. It is intentionally explicit
about CRS, resolution, grid origin, resampling, and parcel masking.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable


def align_bounds(
    bounds: tuple[float, float, float, float],
    resolution: float,
    origin_x: float,
    origin_y: float,
) -> tuple[float, float, float, float]:
    """Snap bounds outward to a grid anchored at origin_x, origin_y."""
    if resolution <= 0:
        raise ValueError("Resolution must be positive.")
    left, bottom, right, top = bounds
    aligned_left = origin_x + math.floor((left - origin_x) / resolution) * resolution
    aligned_right = origin_x + math.ceil((right - origin_x) / resolution) * resolution
    aligned_bottom = (
        origin_y + math.floor((bottom - origin_y) / resolution) * resolution
    )
    aligned_top = origin_y + math.ceil((top - origin_y) / resolution) * resolution
    return aligned_left, aligned_bottom, aligned_right, aligned_top


def _resampling(name: str):
    from rasterio.enums import Resampling

    values = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    try:
        return values[name]
    except KeyError as error:
        raise ValueError(f"Unsupported resampling kernel: {name}") from error


def _clip_window(window, width: int, height: int):
    from rasterio.windows import Window

    column_start = max(0, int(math.floor(window.col_off)))
    row_start = max(0, int(math.floor(window.row_off)))
    column_stop = min(width, int(math.ceil(window.col_off + window.width)))
    row_stop = min(height, int(math.ceil(window.row_off + window.height)))
    if column_stop <= column_start or row_stop <= row_start:
        return None
    return Window(
        column_start,
        row_start,
        column_stop - column_start,
        row_stop - row_start,
    )


def _north_up_window(bounds, transform):
    """Return a floating window without invoking NumPy linear algebra.

    Lane B creates a north-up target grid, so the affine rotation terms must
    be zero.  Computing the inverse directly is both cheaper per parcel and
    avoids a platform-specific crash observed in ``rasterio.from_bounds`` on
    the isolated Windows runtime.
    """
    from rasterio.windows import Window

    if transform.a <= 0 or transform.e >= 0 or transform.b != 0 or transform.d != 0:
        raise ValueError("Parcel extraction requires a north-up target grid.")
    left, bottom, right, top = bounds
    column_start = (left - transform.c) / transform.a
    column_stop = (right - transform.c) / transform.a
    row_start = (top - transform.f) / transform.e
    row_stop = (bottom - transform.f) / transform.e
    return Window(
        column_start,
        row_start,
        column_stop - column_start,
        row_stop - row_start,
    )


def _parcel_means(
    array,
    geometries: Iterable,
    transform,
    *,
    all_touched: bool,
):
    import numpy as np
    from rasterio.features import geometry_mask
    from rasterio.windows import transform as window_transform
    from shapely.geometry import mapping

    bands, height, width = array.shape
    rows = []
    for geometry in geometries:
        if geometry is None or geometry.is_empty:
            rows.append(np.full(bands, np.nan, dtype=np.float32))
            continue
        window = _clip_window(
            _north_up_window(geometry.bounds, transform), width, height
        )
        if window is None:
            rows.append(np.full(bands, np.nan, dtype=np.float32))
            continue
        row_start = int(window.row_off)
        row_stop = row_start + int(window.height)
        column_start = int(window.col_off)
        column_stop = column_start + int(window.width)
        tile = array[:, row_start:row_stop, column_start:column_stop]
        mask = geometry_mask(
            [mapping(geometry)],
            out_shape=(int(window.height), int(window.width)),
            transform=window_transform(window, transform),
            invert=True,
            all_touched=all_touched,
        )
        means = np.full(bands, np.nan, dtype=np.float32)
        for band in range(bands):
            values = tile[band]
            selected = values[mask & np.isfinite(values)]
            if selected.size:
                means[band] = float(selected.mean(dtype=np.float64))
        rows.append(means)
    return np.stack(rows, axis=0)


def recompute(
    raster_paths: list[str | Path],
    parcel_path: str | Path,
    output_path: str | Path,
    *,
    id_column: str,
    target_crs: str,
    resolution: float,
    origin_x: float,
    origin_y: float,
    resampling: str,
    all_touched: bool = False,
) -> dict:
    """Create an N x T x B tensor of parcel means on one declared grid."""
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    if not raster_paths:
        raise ValueError("At least one raster path is required.")
    parcels = gpd.read_file(parcel_path)
    if parcels.crs is None:
        raise ValueError("Parcel file has no CRS.")
    if id_column not in parcels.columns:
        raise ValueError(f"Missing parcel identifier column: {id_column}")
    if parcels[id_column].duplicated().any():
        raise ValueError(f"Parcel identifiers are not unique: {id_column}")
    parcels = parcels.to_crs(target_crs)
    if parcels.empty:
        raise ValueError("Parcel file is empty.")

    aligned = align_bounds(
        tuple(float(value) for value in parcels.total_bounds),
        resolution,
        origin_x,
        origin_y,
    )
    left, bottom, right, top = aligned
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    if width <= 0 or height <= 0:
        raise ValueError("Aligned target grid is empty.")
    transform = from_origin(left, top, resolution, resolution)
    kernel = _resampling(resampling)

    time_features = []
    band_count = None
    raster_metadata = []
    for raster_path in [Path(path) for path in raster_paths]:
        with rasterio.open(raster_path) as source:
            if source.crs is None:
                raise ValueError(f"Raster has no CRS: {raster_path}")
            if band_count is None:
                band_count = source.count
            elif source.count != band_count:
                raise ValueError(
                    "Every raster must have the same band count for an N x T x B tensor."
                )

            destination = np.full(
                (source.count, height, width), np.nan, dtype=np.float32
            )
            for band in range(1, source.count + 1):
                reproject(
                    source=rasterio.band(source, band),
                    destination=destination[band - 1],
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=source.nodata,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    dst_nodata=np.nan,
                    resampling=kernel,
                    init_dest_nodata=True,
                )
            time_features.append(
                _parcel_means(
                    destination,
                    parcels.geometry,
                    transform,
                    all_touched=all_touched,
                )
            )
            raster_metadata.append(
                {
                    "path": str(raster_path.resolve()),
                    "source_crs": str(source.crs),
                    "source_transform": tuple(source.transform),
                    "source_nodata": source.nodata,
                    "bands": source.count,
                }
            )

    features = np.stack(time_features, axis=1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        ids=parcels[id_column].to_numpy(),
        features=features,
        raster_paths=np.asarray([str(Path(path)) for path in raster_paths]),
    )

    report = {
        "lane": "B_raster_reprojection_and_recomputation",
        "output": str(output_path.resolve()),
        "parcel_path": str(Path(parcel_path).resolve()),
        "parcel_count": int(len(parcels)),
        "id_column": id_column,
        "target_crs": target_crs,
        "resolution": resolution,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "aligned_bounds": aligned,
        "width": width,
        "height": height,
        "resampling": resampling,
        "aggregation": "pixel-center mean" if not all_touched else "all-touched mean",
        "feature_shape": list(features.shape),
        "rasters": raster_metadata,
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproject raster inputs to one fixed grid and recompute parcel means."
    )
    parser.add_argument("--rasters", nargs="+", required=True)
    parser.add_argument("--parcels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--id-column", required=True)
    parser.add_argument("--target-crs", default="EPSG:32632")
    parser.add_argument("--resolution", type=float, default=10.0)
    parser.add_argument("--origin-x", type=float, required=True)
    parser.add_argument("--origin-y", type=float, required=True)
    parser.add_argument(
        "--resampling",
        choices=("nearest", "bilinear", "cubic"),
        default="bilinear",
    )
    parser.add_argument("--all-touched", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = recompute(
        args.rasters,
        args.parcels,
        args.output,
        id_column=args.id_column,
        target_crs=args.target_crs,
        resolution=args.resolution,
        origin_x=args.origin_x,
        origin_y=args.origin_y,
        resampling=args.resampling,
        all_touched=args.all_touched,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
