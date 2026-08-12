"""Monthly multiview feature extraction helpers for Direction 1."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

from direction1_grid_roundtrip import EDGE_PADDING_PIXELS, LAMBERT93, registry_affines


S2_CHANNELS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S1A_CHANNELS = ["S1A_0", "S1A_1", "S1A_2"]
S1D_CHANNELS = ["S1D_0", "S1D_1", "S1D_2"]
FEATURE_CHANNELS = [*S2_CHANNELS, *S1A_CHANNELS, *S1D_CHANNELS]
SENSOR_ORDER = ["s2", "s1a", "s1d"]


def month_key(value: int | str) -> str:
    parsed = datetime.strptime(str(int(value)), "%Y%m%d")
    return parsed.strftime("%Y-%m")


def month_axis(date_groups: list[list[int]]) -> list[str]:
    keys = sorted({month_key(value) for dates in date_groups for value in dates})
    if not keys:
        raise ValueError("At least one acquisition date is required")
    start_year, start_month = map(int, keys[0].split("-"))
    end_year, end_month = map(int, keys[-1].split("-"))
    result: list[str] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        result.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return result


def monthly_composite(
    array: np.ndarray,
    dates: list[int],
    months: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Average acquisitions inside fixed calendar months and return presence flags."""
    source = np.asarray(array, dtype=np.float32)
    if source.ndim != 4 or len(source) != len(dates):
        raise ValueError("Monthly input must be T x C x H x W with one date per T")
    output = np.zeros((len(months), *source.shape[1:]), dtype=np.float32)
    presence = np.zeros(len(months), dtype=np.uint8)
    keys = np.asarray([month_key(value) for value in dates])
    for index, month in enumerate(months):
        selected = keys == month
        if selected.any():
            output[index] = source[selected].mean(axis=0, dtype=np.float32)
            presence[index] = 1
    return output, presence


def _batched_roundtrip(
    array: np.ndarray,
    row: dict[str, Any],
    *,
    method: Resampling,
    categorical: bool,
) -> np.ndarray:
    original = np.asarray(array)
    if original.ndim < 2:
        raise ValueError("A raster tensor needs at least two spatial dimensions")
    leading = original.shape[:-2]
    source = original.reshape((-1, original.shape[-2], original.shape[-1]))
    dtype = original.dtype if categorical else np.dtype("float32")
    source = source.astype(dtype, copy=False)
    native_transform, target_transform, native_crs = registry_affines(row)
    padded_transform = native_transform * Affine.translation(
        -EDGE_PADDING_PIXELS, -EDGE_PADDING_PIXELS
    )
    padded = np.pad(
        source,
        ((0, 0), (EDGE_PADDING_PIXELS, EDGE_PADDING_PIXELS), (EDGE_PADDING_PIXELS, EDGE_PADDING_PIXELS)),
        mode="edge",
    )
    target_shape = (source.shape[0], int(row["l93_height"]), int(row["l93_width"]))
    if categorical:
        target = np.zeros(target_shape, dtype=dtype)
        result = np.zeros(source.shape, dtype=dtype)
        warp_options: dict[str, Any] = {}
    else:
        target = np.full(target_shape, np.nan, dtype=dtype)
        result = np.full(source.shape, np.nan, dtype=dtype)
        warp_options = {"dst_nodata": np.nan}
    reproject(
        source=padded,
        destination=target,
        src_transform=padded_transform,
        src_crs=native_crs,
        dst_transform=target_transform,
        dst_crs=LAMBERT93,
        resampling=method,
        init_dest_nodata=True,
        num_threads=1,
        **warp_options,
    )
    back_options = {} if categorical else {"src_nodata": np.nan, "dst_nodata": np.nan}
    reproject(
        source=target,
        destination=result,
        src_transform=target_transform,
        src_crs=LAMBERT93,
        dst_transform=native_transform,
        dst_crs=native_crs,
        resampling=method,
        init_dest_nodata=True,
        num_threads=1,
        **back_options,
    )
    if not categorical and not np.isfinite(result).all():
        raise RuntimeError("Batched continuous round-trip produced non-finite native pixels")
    return result.reshape((*leading, source.shape[-2], source.shape[-1]))


def roundtrip_continuous_batched(
    array: np.ndarray, row: dict[str, Any], *, resampling: str
) -> np.ndarray:
    if resampling not in {"nearest", "bilinear"}:
        raise ValueError("Continuous resampling must be nearest or bilinear")
    method = Resampling.nearest if resampling == "nearest" else Resampling.bilinear
    return _batched_roundtrip(array, row, method=method, categorical=False)


def roundtrip_categorical_batched(array: np.ndarray, row: dict[str, Any]) -> np.ndarray:
    return _batched_roundtrip(
        array, row, method=Resampling.nearest, categorical=True
    )


def parcel_monthly_mean(feature_cube: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return M x C parcel means, or all-NaN values when a mask vanished."""
    features = np.asarray(feature_cube, dtype=np.float32)
    selected = np.asarray(mask, dtype=bool)
    if features.ndim != 4 or selected.shape != features.shape[-2:]:
        raise ValueError("Feature cube and parcel mask shapes are incompatible")
    if not selected.any():
        return np.full(features.shape[:2], np.nan, dtype=np.float32)
    return features[:, :, selected].mean(axis=-1, dtype=np.float32)


def combine_sensor_composites(
    s2: np.ndarray, s1a: np.ndarray, s1d: np.ndarray
) -> np.ndarray:
    if not (len(s2) == len(s1a) == len(s1d)):
        raise ValueError("Sensor composites must share the same month axis")
    return np.concatenate([s2, s1a, s1d], axis=1).astype(np.float32, copy=False)

