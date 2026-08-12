"""Deterministic native/Lambert-93 round-trip transforms for Direction 1."""

from __future__ import annotations

from typing import Any

import numpy as np
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject


LAMBERT93 = CRS.from_epsg(2154)
EDGE_PADDING_PIXELS = 2


def registry_affines(row: dict[str, Any]) -> tuple[Affine, Affine, CRS]:
    native = Affine(
        float(row["native_pixel_width"]),
        0.0,
        float(row["native_x_origin"]),
        0.0,
        float(row["native_pixel_height"]),
        float(row["native_y_origin"]),
    )
    lambert93 = Affine(
        float(row["l93_pixel_width"]),
        0.0,
        float(row["l93_x_origin"]),
        0.0,
        float(row["l93_pixel_height"]),
        float(row["l93_y_origin"]),
    )
    return native, lambert93, CRS.from_string(str(row["native_crs"]))


def _layers(array: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    source = np.asarray(array)
    if source.ndim < 2:
        raise ValueError("A raster tensor needs at least two spatial dimensions")
    leading = tuple(int(value) for value in source.shape[:-2])
    return source.reshape((-1, source.shape[-2], source.shape[-1])), leading


def roundtrip_continuous(
    array: np.ndarray,
    row: dict[str, Any],
    *,
    resampling: str,
) -> np.ndarray:
    """Round-trip a continuous tensor through its frozen Lambert-93 window."""
    if resampling not in {"nearest", "bilinear"}:
        raise ValueError("Continuous resampling must be 'nearest' or 'bilinear'")
    method = Resampling.nearest if resampling == "nearest" else Resampling.bilinear
    source, leading = _layers(np.asarray(array, dtype=np.float32))
    native_transform, target_transform, native_crs = registry_affines(row)
    padded_transform = native_transform * Affine.translation(
        -EDGE_PADDING_PIXELS, -EDGE_PADDING_PIXELS
    )
    target_shape = (int(row["l93_height"]), int(row["l93_width"]))
    result = np.full(source.shape, np.nan, dtype=np.float32)
    for index, layer in enumerate(source):
        padded = np.pad(layer, EDGE_PADDING_PIXELS, mode="edge")
        target = np.full(target_shape, np.nan, dtype=np.float32)
        reproject(
            source=padded,
            destination=target,
            src_transform=padded_transform,
            src_crs=native_crs,
            dst_transform=target_transform,
            dst_crs=LAMBERT93,
            dst_nodata=np.nan,
            resampling=method,
            init_dest_nodata=True,
            num_threads=1,
        )
        reproject(
            source=target,
            destination=result[index],
            src_transform=target_transform,
            src_crs=LAMBERT93,
            src_nodata=np.nan,
            dst_transform=native_transform,
            dst_crs=native_crs,
            dst_nodata=np.nan,
            resampling=method,
            init_dest_nodata=True,
            num_threads=1,
        )
    if not np.isfinite(result).all():
        raise RuntimeError("Continuous round-trip produced non-finite native pixels")
    return result.reshape((*leading, source.shape[-2], source.shape[-1]))


def roundtrip_categorical(array: np.ndarray, row: dict[str, Any]) -> np.ndarray:
    """Round-trip a categorical tensor with nearest-neighbour resampling only."""
    original = np.asarray(array)
    source, leading = _layers(original)
    native_transform, target_transform, native_crs = registry_affines(row)
    padded_transform = native_transform * Affine.translation(
        -EDGE_PADDING_PIXELS, -EDGE_PADDING_PIXELS
    )
    target_shape = (int(row["l93_height"]), int(row["l93_width"]))
    result = np.zeros(source.shape, dtype=original.dtype)
    for index, layer in enumerate(source):
        padded = np.pad(layer, EDGE_PADDING_PIXELS, mode="edge")
        target = np.zeros(target_shape, dtype=original.dtype)
        reproject(
            source=padded,
            destination=target,
            src_transform=padded_transform,
            src_crs=native_crs,
            dst_transform=target_transform,
            dst_crs=LAMBERT93,
            resampling=Resampling.nearest,
            init_dest_nodata=True,
            num_threads=1,
        )
        reproject(
            source=target,
            destination=result[index],
            src_transform=target_transform,
            src_crs=LAMBERT93,
            dst_transform=native_transform,
            dst_crs=native_crs,
            resampling=Resampling.nearest,
            init_dest_nodata=True,
            num_threads=1,
        )
    return result.reshape((*leading, source.shape[-2], source.shape[-1]))


def apply_grid_condition(
    array: np.ndarray,
    row: dict[str, Any],
    *,
    condition: str,
    categorical: bool,
) -> np.ndarray:
    """Apply one of the three frozen grid conditions to a raster tensor."""
    source = np.asarray(array)
    if condition == "native_reference":
        return source.copy()
    if condition == "lambert93_roundtrip_nearest":
        return (
            roundtrip_categorical(source, row)
            if categorical
            else roundtrip_continuous(source, row, resampling="nearest")
        )
    if condition == "lambert93_roundtrip_bilinear":
        return (
            roundtrip_categorical(source, row)
            if categorical
            else roundtrip_continuous(source, row, resampling="bilinear")
        )
    raise ValueError(f"Unknown grid condition: {condition}")
