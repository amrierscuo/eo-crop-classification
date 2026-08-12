"""Render deterministic study-area assets for research direction 3.

The publication PNG is composed with Pillow instead of a GUI/backend-dependent
Matplotlib renderer. Full WGS84 GeoJSON layers are exported for the future
GitHub Pages/ArcGIS Maps SDK viewer. No online basemap is required.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize
from rasterio.transform import from_bounds


PROJECT = Path(__file__).resolve().parents[1]
BACKGROUND = "#050c14"
PANEL_BACKGROUND = "#081523"
TEXT = "#f4f8fc"
MUTED = "#9db0c3"
PALETTE = (
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ab",
    "#6b8fd6",
    "#e38d4f",
    "#d45d87",
    "#65a8a0",
    "#88ad55",
    "#d8ba4c",
    "#9673b8",
    "#e78fa8",
    "#a78069",
    "#8fa1ad",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output-directory",
        default=str(PROJECT / "notebook_outputs" / "03_direction" / "figures"),
    )
    return result


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        str(Path("C:/Windows/Fonts") / ("seguisb.ttf" if bold else "segoeui.ttf")),
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def parcel_raster(
    frame: gpd.GeoDataFrame,
    max_width: int,
    max_height: int,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    frame = frame.to_crs("EPSG:2154")
    xmin, ymin, xmax, ymax = (float(value) for value in frame.total_bounds)
    aspect = (xmax - xmin) / (ymax - ymin)
    if max_width / max_height > aspect:
        height = max_height
        width = max(1, round(height * aspect))
    else:
        width = max_width
        height = max(1, round(width / aspect))
    labels = sorted(frame["class_id"].dropna().astype(int).unique().tolist())
    code_by_label = {label: index + 1 for index, label in enumerate(labels)}
    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
    class_grid = rasterize(
        (
            (geometry, code_by_label[int(value)])
            for geometry, value in zip(frame.geometry, frame["class_id"], strict=True)
            if geometry is not None and not geometry.is_empty
        ),
        out_shape=(height, width),
        fill=0,
        transform=transform,
        dtype="uint8",
    )
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for index, label in enumerate(labels):
        colour = PALETTE[index % len(PALETTE)]
        rgb = tuple(int(colour[offset : offset + 2], 16) for offset in (1, 3, 5))
        rgba[class_grid == code_by_label[label]] = (*rgb, 238)
    edge_grid = rasterize(
        (
            (geometry.boundary, 1)
            for geometry in frame.geometry
            if geometry is not None and not geometry.is_empty
        ),
        out_shape=(height, width),
        fill=0,
        transform=transform,
        all_touched=True,
        dtype="uint8",
    )
    rgba[edge_grid == 1] = np.array([255, 255, 255, 125], dtype=np.uint8)
    return Image.fromarray(rgba, mode="RGBA"), (xmin, ymin, xmax, ymax)


def draw_north_arrow(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.text((x, y - 68), "N", font=font(30, bold=True), fill=TEXT, anchor="mm")
    draw.polygon([(x, y - 36), (x - 15, y + 5), (x, y - 4), (x + 15, y + 5)], fill=TEXT)
    draw.line((x, y - 30, x, y + 43), fill=TEXT, width=5)


def draw_panel(
    canvas: Image.Image,
    frame: gpd.GeoDataFrame,
    box: tuple[int, int, int, int],
    title: str,
    scale_metres: float,
    scale_label: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=24, fill=PANEL_BACKGROUND, outline="#183149", width=3)
    draw.text((left + 36, top + 32), title, font=font(38, bold=True), fill=TEXT)
    draw.text(
        (left + 36, top + 86),
        f"{len(frame):,} parcels \u00b7 EPSG:2154 display",
        font=font(24),
        fill=MUTED,
    )
    map_left, map_top = left + 34, top + 135
    map_right, map_bottom = right - 34, bottom - 34
    image, bounds = parcel_raster(frame, map_right - map_left, map_bottom - map_top)
    paste_x = map_left + ((map_right - map_left) - image.width) // 2
    paste_y = map_top + ((map_bottom - map_top) - image.height) // 2
    canvas.alpha_composite(image, (paste_x, paste_y))
    draw.rectangle(
        (paste_x, paste_y, paste_x + image.width, paste_y + image.height),
        outline="#32516b",
        width=2,
    )
    xmin, _, xmax, _ = bounds
    bar_pixels = max(80, round(scale_metres / (xmax - xmin) * image.width))
    bar_x = paste_x + 45
    bar_y = paste_y + image.height - 48
    draw.line((bar_x, bar_y, bar_x + bar_pixels, bar_y), fill=TEXT, width=7)
    draw.line((bar_x, bar_y - 10, bar_x, bar_y + 10), fill=TEXT, width=4)
    draw.line((bar_x + bar_pixels, bar_y - 10, bar_x + bar_pixels, bar_y + 10), fill=TEXT, width=4)
    draw.text(
        (bar_x + bar_pixels // 2, bar_y - 38),
        scale_label,
        font=font(22, bold=True),
        fill=TEXT,
        anchor="mm",
    )
    draw_north_arrow(draw, paste_x + image.width - 70, paste_y + 100)


def render_static(belle: gpd.GeoDataFrame, mainland: gpd.GeoDataFrame, target: Path) -> None:
    canvas = Image.new("RGBA", (3000, 1600), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (90, 56),
        "Direction 3 \u00b7 Controlled CRS and resampling experiments",
        font=font(60, bold=True),
        fill=TEXT,
    )
    draw.text(
        (92, 142),
        "Archived public parcel geometries \u00b7 deterministic offline rendering",
        font=font(30),
        fill=MUTED,
    )
    draw_panel(
        canvas,
        belle,
        (70, 225, 1470, 1500),
        "Belle-\u00cele \u00b7 temporal sensitivity",
        2000,
        "2 km",
    )
    draw_panel(
        canvas,
        mainland,
        (1530, 225, 2930, 1500),
        "FRH04 mainland \u00b7 external replication",
        3000,
        "3 km",
    )
    canvas.convert("RGB").save(target, format="PNG", optimize=True, compress_level=9, dpi=(300, 300))


def write_svg_wrapper(png: Path, svg: Path) -> None:
    encoded = base64.b64encode(png.read_bytes()).decode("ascii")
    svg.write_text(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"3000\" height=\"1600\" "
        "viewBox=\"0 0 3000 1600\">\n"
        f"  <image width=\"3000\" height=\"1600\" href=\"data:image/png;base64,{encoded}\"/>\n"
        "</svg>\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    output_directory = Path(args.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    belle_path = PROJECT / "data/lane_b_pilot/prepared/belle_ile_2017_l2a_parcels.gpkg"
    mainland_path = (
        PROJECT
        / "data/lane_b_external/prepared/"
        "frh04_mainland_cell_17_453_2017_common_coverage_parcels.gpkg"
    )
    print("Loading archived parcel geometries...", flush=True)
    belle = gpd.read_file(belle_path)
    mainland = gpd.read_file(mainland_path)
    print(f"Loaded Belle-Ile={len(belle):,}; FRH04={len(mainland):,}", flush=True)

    png = output_directory / "direction3_study_areas.png"
    svg = output_directory / "direction3_study_areas.svg"
    render_static(belle, mainland, png)
    write_svg_wrapper(png, svg)
    print("Static study-area assets complete.", flush=True)

    web_directory = output_directory.parent / "web_layers"
    web_directory.mkdir(parents=True, exist_ok=True)
    exports = {}
    for name, frame in (("belle_ile", belle), ("frh04_mainland", mainland)):
        target = web_directory / f"{name}_parcels.geojson"
        target.write_text(frame.to_crs("EPSG:4326").to_json(drop_id=True), encoding="utf-8")
        exports[name] = {
            "path": str(target),
            "feature_count": int(len(frame)),
            "crs": "EPSG:4326",
        }
        print(f"Exported {target.name}", flush=True)
    manifest = web_directory / "layers.json"
    manifest.write_text(json.dumps(exports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(png)
    print(svg)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
