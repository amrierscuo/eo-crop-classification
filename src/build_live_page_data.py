"""Pack the direction 3 parcels and satellite series into site/live/data.js.

Standard library only. The values are the ones already published in
notebook_outputs/03_direction (native UTM grid, nearest neighbour).
"""

from __future__ import annotations

import argparse
import array
import ast
import base64
import json
import math
import struct
import zipfile
from pathlib import Path

AREAS = {
    "mainland": ("frh04_mainland", "frh04_mainland_parcels.geojson"),
    "island": ("belle_v3", "belle_ile_parcels.geojson"),
}
# Order of the crops in the page. Rapeseed and orchards have too few fields to be judged.
CROPS = ["permanent meadows", "temporary meadows", "wheat", "barley", "corn", "rapeseed", "orchards"]
MISSING = -32768
TOLERANCE = 1.5  # metres, far below the 10 m pixel


def read_npy(blob: bytes):
    size = struct.unpack("<H", blob[8:10])[0]
    header = ast.literal_eval(blob[10 : 10 + size].decode("latin1"))
    if header["fortran_order"]:
        raise ValueError("C order expected")
    return header["descr"], header["shape"], blob[10 + size :]


def simplify(points: list, tolerance: float) -> list:
    """Douglas-Peucker on a closed ring."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        (ax, ay), (bx, by) = points[a], points[b]
        length = math.hypot(bx - ax, by - ay)
        far, index = 0.0, None
        for i in range(a + 1, b):
            x, y = points[i]
            gap = abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / length if length else math.hypot(x - ax, y - ay)
            if gap > far:
                far, index = gap, i
        if index is not None and far > tolerance:
            keep.add(index)
            stack += [(a, index), (index, b)]
    return [points[i] for i in sorted(keep)]


def ring_area(ring: list) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:]))) / 2


def build_area(root: Path, run: str, layer: str) -> dict:
    base = root / "notebook_outputs" / "03_direction"
    with zipfile.ZipFile(base / "full_run" / run / "features" / "features_utm30_nearest.npz") as bundle:
        ids = array.array("q", read_npy(bundle.read("ids.npy"))[2])
        descr, shape, raw = read_npy(bundle.read("features.npy"))
        kind, count, text = read_npy(bundle.read("raster_paths.npy"))
    if descr != "<f4" or shape != (len(ids), 12, 10):
        raise ValueError(f"unexpected features: {descr} {shape}")
    width = 4 * int(kind[2:])
    names = [text[i * width : (i + 1) * width].decode("utf-32-le").rstrip("\0") for i in range(count[0])]
    dates = [name.replace("\\", "/").split("/")[-1][:10] for name in names]
    values = array.array("h", (MISSING if math.isnan(v) else round(v) for v in array.array("f", raw)))

    layers = json.loads((base / "web_layers" / layer).read_text("utf-8"))
    parcels = {feature["properties"]["parcel_id"]: feature for feature in layers["features"]}
    shapes = {}
    for parcel in ids:
        geometry = parcels[parcel]["geometry"]
        shapes[parcel] = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    points = [p for polygons in shapes.values() for rings in polygons for ring in rings for p in ring]
    west, south = min(p[0] for p in points), min(p[1] for p in points)
    north = max(p[1] for p in points)
    # Local metres, enough for a 15 km area
    mx, my = 111320 * math.cos(math.radians((south + north) / 2)), 111132.0

    fields = []
    for parcel in ids:
        rings, area = [], 0.0
        for polygon in shapes[parcel]:
            for number, ring in enumerate(polygon):
                metres = [((p[0] - west) * mx, (north - p[1]) * my) for p in ring]
                area += ring_area(metres) * (1 if number == 0 else -1)
                flat, last = [], (0, 0)
                for x, y in simplify(metres, TOLERANCE)[:-1]:
                    point = (round(x), round(y))
                    flat += [point[0] - last[0], point[1] - last[1]]
                    last = point
                rings.append(flat)
        fields.append([CROPS.index(parcels[parcel]["properties"]["class_name"]), round(area / 1000) / 10, rings])
    return {
        "dates": dates,
        "size": [round((max(p[0] for p in points) - west) * mx), round((north - south) * my)],
        "origin": [round(west, 6), round(north, 6)],
        "fields": fields,
        "values": base64.b64encode(values.tobytes()).decode("ascii"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    payload = {name: build_area(root, *source) for name, source in AREAS.items()}
    target = root / "site" / "live" / "data.js"
    text = (
        "// Written by src/build_live_page_data.py\nconst DATA = "
        + json.dumps(payload, separators=(",", ":"))
        + ';\nif (typeof module !== "undefined") module.exports = DATA;\n'
    )
    target.write_bytes(text.encode("utf-8"))
    for name, area in payload.items():
        print(name, len(area["fields"]), "fields", area["size"], "m", area["dates"][0], area["dates"][-1])
    print(target.name, len(text) // 1024, "KB")


if __name__ == "__main__":
    main()
