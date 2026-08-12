"""Validate FTW Rwanda inputs and create the frozen direction-2 data audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont


LAYERS = {
    "window_a": "s2_images/window_a",
    "window_b": "s2_images/window_b",
    "semantic_2class": "label_masks/semantic_2class",
    "semantic_3class": "label_masks/semantic_3class",
    "instance": "label_masks/instance",
}
EXPECTED_SPLITS = {"train": 57, "val": 6, "test": 7}
SEMANTIC_CLASSES = {0: "background", 1: "field_interior", 2: "field_boundary", 3: "unlabelled_ignore"}


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _profile_signature(dataset: rasterio.io.DatasetReader) -> tuple[object, ...]:
    return (
        dataset.width,
        dataset.height,
        dataset.crs.to_string() if dataset.crs else None,
        tuple(dataset.transform),
    )


def _profiles_aligned(signatures: dict[str, tuple[object, ...]]) -> bool:
    reference = next(iter(signatures.values()))
    for candidate in signatures.values():
        if candidate[:3] != reference[:3]:
            return False
        if not np.allclose(
            np.asarray(candidate[3], dtype=float),
            np.asarray(reference[3], dtype=float),
            rtol=0.0,
            atol=1e-12,
        ):
            return False
    return True


def _stretch_rgb(array: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(array[:3], 0, -1).astype(np.float32)
    output = np.empty_like(rgb)
    for channel in range(3):
        band = rgb[..., channel]
        low, high = np.percentile(band[np.isfinite(band)], [2, 98])
        output[..., channel] = np.clip((band - low) / max(high - low, 1e-6), 0, 1)
    return output


def audit_dataset(root: Path) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    chips_path = root / "chips_rwanda.parquet"
    chips = gpd.read_parquet(chips_path).sort_values("aoi_id").reset_index(drop=True)
    split_counts = chips["split"].value_counts().to_dict()
    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(f"Unexpected splits: {split_counts}")

    rows: list[dict[str, object]] = []
    total_class_counts: Counter[int] = Counter()
    layer_hashes: list[dict[str, object]] = []
    for record in chips.itertuples(index=False):
        aoi_id = str(record.aoi_id)
        paths = {name: root / relative / f"{aoi_id}.tif" for name, relative in LAYERS.items()}
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise RuntimeError(f"Missing inputs for AOI {aoi_id}: {missing}")

        signatures = {}
        arrays = {}
        for layer, path in paths.items():
            with rasterio.open(path) as dataset:
                signatures[layer] = _profile_signature(dataset)
                arrays[layer] = dataset.read()
            layer_hashes.append(
                {
                    "aoi_id": aoi_id,
                    "split": record.split,
                    "layer": layer,
                    "relative_path": path.relative_to(root.parent.parent).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        if not _profiles_aligned(signatures):
            raise RuntimeError(f"Raster grid mismatch for AOI {aoi_id}: {signatures}")

        semantic = arrays["semantic_3class"][0]
        instance = arrays["instance"][0]
        counts = Counter(dict(zip(*np.unique(semantic, return_counts=True))))
        total_class_counts.update(counts)
        unexpected = sorted(set(counts) - set(SEMANTIC_CLASSES))
        if unexpected:
            raise RuntimeError(f"Unexpected semantic values for {aoi_id}: {unexpected}")
        valid = semantic != 3
        labelled_instances = np.unique(instance[(instance > 0) & valid])
        geometry_bounds = record.geometry.bounds
        rows.append(
            {
                "aoi_id": aoi_id,
                "split": record.split,
                "min_lon": geometry_bounds[0],
                "min_lat": geometry_bounds[1],
                "max_lon": geometry_bounds[2],
                "max_lat": geometry_bounds[3],
                "background_pixels": int(counts.get(0, 0)),
                "interior_pixels": int(counts.get(1, 0)),
                "boundary_pixels": int(counts.get(2, 0)),
                "ignore_pixels": int(counts.get(3, 0)),
                "valid_fraction": float(valid.mean()),
                "labelled_instances": int(len(labelled_instances)),
                "window_a_min": int(arrays["window_a"].min()),
                "window_a_max": int(arrays["window_a"].max()),
                "window_b_min": int(arrays["window_b"].min()),
                "window_b_max": int(arrays["window_b"].max()),
                "pixel_width_degrees": float(signatures["window_a"][3][0]),
                "pixel_height_degrees": float(signatures["window_a"][3][4]),
                "north_up": bool(signatures["window_a"][3][4] < 0),
                "grid_signature": json.dumps(signatures["window_a"], default=str),
            }
        )

    audit = pd.DataFrame(rows).sort_values(["split", "aoi_id"]).reset_index(drop=True)
    source_manifest = pd.DataFrame(layer_hashes).sort_values(["aoi_id", "layer"])
    total_pixels = sum(total_class_counts.values())
    class_table = pd.DataFrame(
        [
            {
                "class_id": class_id,
                "class_name": class_name,
                "pixels": int(total_class_counts.get(class_id, 0)),
                "fraction_all_pixels": total_class_counts.get(class_id, 0) / total_pixels,
            }
            for class_id, class_name in SEMANTIC_CLASSES.items()
        ]
    )
    valid_pixels = total_pixels - total_class_counts.get(3, 0)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Fields of the World - Rwanda",
        "chips": int(len(chips)),
        "split_counts": {key: int(value) for key, value in split_counts.items()},
        "crs": chips.crs.to_string(),
        "layers": LAYERS,
        "semantic_classes": SEMANTIC_CLASSES,
        "total_pixels": int(total_pixels),
        "valid_pixels": int(valid_pixels),
        "ignore_pixels": int(total_class_counts.get(3, 0)),
        "valid_fraction": float(valid_pixels / total_pixels),
        "labelled_instances_sum_by_tile": int(audit["labelled_instances"].sum()),
        "all_raster_grids_aligned_within_aoi": True,
        "north_up_tiles": int(audit["north_up"].sum()),
        "south_up_tiles": int((~audit["north_up"]).sum()),
        "orientation_note": (
            "The released Rwanda GeoTIFF transforms use a positive pixel height. "
            "Pixel-space training is unaffected; geospatial exports must preserve each source transform."
        ),
        "presence_only_evaluation_rule": "class 3 is excluded from loss and every metric",
    }
    return chips, audit, class_table, source_manifest, summary


def plot_split_map(chips: gpd.GeoDataFrame, target: Path) -> None:
    colours = {"train": (46, 125, 50), "val": (249, 168, 37), "test": (198, 40, 40)}
    width, height, padding = 1600, 1600, 150
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=28)
    small_font = ImageFont.load_default(size=24)
    min_x, min_y, max_x, max_y = chips.total_bounds
    scale = min((width - 2 * padding) / (max_x - min_x), (height - 2 * padding) / (max_y - min_y))

    def project(x: float, y: float) -> tuple[float, float]:
        return padding + (x - min_x) * scale, height - padding - (y - min_y) * scale

    for split in ["train", "val", "test"]:
        subset = chips[chips["split"] == split]
        for geometry in subset.geometry:
            polygons = geometry.geoms if geometry.geom_type == "MultiPolygon" else [geometry]
            for polygon in polygons:
                points = [project(x, y) for x, y in polygon.exterior.coords]
                draw.polygon(points, fill=colours[split], outline=(255, 255, 255), width=2)
    draw.text((padding, 45), "FTW Rwanda: frozen spatial split", fill=(25, 25, 25), font=font)
    legend_y = 92
    for split in ["train", "val", "test"]:
        count = int((chips["split"] == split).sum())
        draw.rectangle((padding, legend_y, padding + 28, legend_y + 28), fill=colours[split])
        draw.text((padding + 40, legend_y - 2), f"{split} (n={count})", fill=(25, 25, 25), font=small_font)
        legend_y += 42
    draw.text((width // 2 - 55, height - 55), "Longitude", fill=(35, 35, 35), font=small_font)
    draw.text((20, height // 2), "Latitude", fill=(35, 35, 35), font=small_font)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=True)


def plot_montage(root: Path, audit: pd.DataFrame, target: Path) -> list[str]:
    selected = []
    for split in ["train", "val", "test"]:
        subset = audit[audit["split"] == split]
        median_fraction = subset["valid_fraction"].median()
        index = (subset["valid_fraction"] - median_fraction).abs().idxmin()
        selected.append(str(audit.loc[index, "aoi_id"]))

    panel_size = 512
    header_height = 70
    gap = 18
    canvas = Image.new(
        "RGB",
        (4 * panel_size + 5 * gap, 3 * (panel_size + header_height) + 4 * gap),
        (248, 248, 248),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    semantic_colours = np.asarray(
        [[32, 32, 32], [90, 174, 97], [255, 213, 79], [189, 189, 189]],
        dtype=np.uint8,
    )
    for row, (split, aoi_id) in enumerate(zip(["train", "val", "test"], selected)):
        with rasterio.open(root / LAYERS["window_a"] / f"{aoi_id}.tif") as dataset:
            window_a = dataset.read()
        with rasterio.open(root / LAYERS["window_b"] / f"{aoi_id}.tif") as dataset:
            window_b = dataset.read()
        with rasterio.open(root / LAYERS["semantic_3class"] / f"{aoi_id}.tif") as dataset:
            semantic = dataset.read(1)
        with rasterio.open(root / LAYERS["instance"] / f"{aoi_id}.tif") as dataset:
            instance = dataset.read(1)
        instance_rgb = np.zeros((*instance.shape, 3), dtype=np.uint8)
        nonzero = instance > 0
        instance_rgb[..., 0][nonzero] = (instance[nonzero] * 37 % 223 + 24).astype(np.uint8)
        instance_rgb[..., 1][nonzero] = (instance[nonzero] * 67 % 223 + 24).astype(np.uint8)
        instance_rgb[..., 2][nonzero] = (instance[nonzero] * 97 % 223 + 24).astype(np.uint8)
        panels = [
            ((255 * _stretch_rgb(window_a)).astype(np.uint8), "Window A - RGB"),
            ((255 * _stretch_rgb(window_b)).astype(np.uint8), "Window B - RGB"),
            (semantic_colours[semantic], "3-class target"),
            (instance_rgb, "Instances"),
        ]
        for column, (image, title) in enumerate(panels):
            x = gap + column * (panel_size + gap)
            y = gap + row * (panel_size + header_height + gap)
            draw.text((x, y), f"{split} - {aoi_id}\n{title}", fill=(25, 25, 25), font=font)
            panel = Image.fromarray(image, mode="RGB").resize(
                (panel_size, panel_size), resample=Image.Resampling.NEAREST
            )
            canvas.paste(panel, (x, y + header_height))
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG", optimize=True)
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/direction2/ftw/rwanda"))
    parser.add_argument("--output", type=Path, default=Path("notebook_outputs/02_direction/audit"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    chips, audit, classes, source_manifest, summary = audit_dataset(args.root)
    audit.to_csv(args.output / "tile_audit.csv", index=False)
    classes.to_csv(args.output / "class_balance.csv", index=False)
    chips[["aoi_id", "split", "geometry"]].to_file(args.output / "split_registry.geojson", driver="GeoJSON")
    chips.drop(columns="geometry").to_csv(args.output / "split_registry.csv", index=False)
    source_manifest.to_csv(args.output / "source_manifest.csv", index=False)
    plot_split_map(chips, args.output / "split_map.png")
    summary["montage_aoi_ids"] = plot_montage(args.root, audit, args.output / "input_montage.png")
    (args.output / "DATA_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
