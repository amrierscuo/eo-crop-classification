"""Render deterministic Direction-2 result figures without a GUI backend."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont


SEMANTIC_COLOURS = np.asarray(
    [[35, 35, 35], [86, 165, 93], [255, 205, 45], [190, 190, 190]], dtype=np.uint8
)


def stretch_rgb(array: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(array[:3], 0, -1).astype(np.float32)
    output = np.empty_like(rgb)
    for channel in range(3):
        band = rgb[..., channel]
        low, high = np.percentile(band, [2, 98])
        output[..., channel] = np.clip((band - low) / max(high - low, 1e-6), 0, 1)
    return (output * 255).astype(np.uint8)


def instance_colours(instance: np.ndarray) -> np.ndarray:
    image = np.zeros((*instance.shape, 3), dtype=np.uint8)
    positive = instance > 0
    image[..., 0][positive] = (instance[positive] * 37 % 223 + 24).astype(np.uint8)
    image[..., 1][positive] = (instance[positive] * 67 % 223 + 24).astype(np.uint8)
    image[..., 2][positive] = (instance[positive] * 97 % 223 + 24).astype(np.uint8)
    return image


def selected_test_ids(audit_path: Path, count: int = 3) -> list[str]:
    audit = pd.read_csv(audit_path)
    test = audit[audit["split"] == "test"].copy()
    test["distance_from_median"] = (test["valid_fraction"] - test["valid_fraction"].median()).abs()
    return test.sort_values(["distance_from_median", "aoi_id"])["aoi_id"].astype(str).head(count).tolist()


def render_montage(
    data_root: Path,
    profile_root: Path,
    experiment_id: str,
    aoi_ids: list[str],
    target: Path,
) -> None:
    panel_size = 512
    header = 70
    gap = 18
    canvas = Image.new(
        "RGB", (4 * panel_size + 5 * gap, len(aoi_ids) * (panel_size + header + gap) + gap), (248, 248, 248)
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=23)
    teacher = experiment_id == "official_ftw_ccby_zero_shot"
    for row, aoi_id in enumerate(aoi_ids):
        with rasterio.open(data_root / "s2_images" / "window_b" / f"{aoi_id}.tif") as source:
            rgb = stretch_rgb(source.read())
        with rasterio.open(data_root / "label_masks" / "semantic_3class" / f"{aoi_id}.tif") as source:
            truth = source.read(1)
        if teacher:
            with np.load(profile_root / "teacher_cache" / "test" / f"{aoi_id}.npz") as cached:
                prediction = np.argmax(cached["probabilities"], axis=0).astype(np.uint8)
            predicted_instances = np.zeros_like(prediction, dtype=np.int32)
        else:
            prediction_dir = profile_root / "predictions" / experiment_id
            with rasterio.open(prediction_dir / f"{aoi_id}_semantic.tif") as source:
                prediction = source.read(1)
            with rasterio.open(prediction_dir / f"{aoi_id}_instances.tif") as source:
                predicted_instances = source.read(1)
        prediction_on_support = prediction.copy()
        prediction_on_support[truth == 3] = 3
        instances_on_support = predicted_instances.copy()
        instances_on_support[truth == 3] = 0
        panels = [
            (rgb, "Window B - RGB"),
            (SEMANTIC_COLOURS[truth], "Reference (gray=ignore)"),
            (SEMANTIC_COLOURS[prediction_on_support], "Prediction on labelled support"),
            (instance_colours(instances_on_support), "Predicted cores on support"),
        ]
        for column, (array, label) in enumerate(panels):
            x = gap + column * (panel_size + gap)
            y = gap + row * (panel_size + header + gap)
            draw.text((x, y), f"{aoi_id}\n{label}", fill=(25, 25, 25), font=font)
            panel = Image.fromarray(array, mode="RGB").resize(
                (panel_size, panel_size), Image.Resampling.NEAREST
            )
            canvas.paste(panel, (x, y + header))
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG", optimize=True)


def render_metric_svg(summary: pd.DataFrame, target: Path) -> None:
    labels = {
        "official_ftw_ccby_zero_shot": "FTW teacher",
        "rwanda_boundary_single_date": "Boundary 1 date",
        "rwanda_boundary_two_date": "Boundary 2 dates",
        "fused_teacher_plus_rwanda_boundary_single_date": "Fused 1 date",
        "fused_teacher_plus_rwanda_boundary_two_date": "Fused 2 dates",
    }
    summary = summary[summary["experiment_id"].isin(labels)].copy()
    summary["order"] = summary["experiment_id"].map({key: index for index, key in enumerate(labels)})
    summary = summary.sort_values("order")
    width, height = 1120, 620
    left, right, top, bottom = 300, 70, 70, 90
    plot_width = width - left - right
    bar_height = 64
    step = 94
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#202020}.label{font-size:20px}.value{font-size:18px}.title{font-size:26px;font-weight:600}.axis{stroke:#888;stroke-width:1}.ci{stroke:#111;stroke-width:3}</style>',
        '<text x="40" y="38" class="title">Boundary F1 with 1-pixel tolerance - frozen Rwanda test tiles</text>',
    ]
    for tick in np.linspace(0, 1, 6):
        x = left + tick * plot_width
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#e2e2e2"/>')
        lines.append(f'<text x="{x:.1f}" y="{height-bottom+35}" text-anchor="middle" class="value">{tick:.1f}</text>')
    colours = ["#355C7D", "#6C5B7B", "#C06C84", "#2E7D32", "#00838F"]
    for index, row in enumerate(summary.itertuples(index=False)):
        y = top + index * step
        mean = float(row.boundary_f1_tol1_mean)
        low = float(row.boundary_f1_tol1_ci_low)
        high = float(row.boundary_f1_tol1_ci_high)
        bar_width = mean * plot_width
        lines.append(f'<text x="{left-18}" y="{y+40}" text-anchor="end" class="label">{html.escape(labels[row.experiment_id])}</text>')
        lines.append(f'<rect x="{left}" y="{y+8}" width="{bar_width:.1f}" height="{bar_height}" rx="5" fill="{colours[index]}"/>')
        x_low, x_high = left + low * plot_width, left + high * plot_width
        lines.append(f'<line x1="{x_low:.1f}" y1="{y+40}" x2="{x_high:.1f}" y2="{y+40}" class="ci"/>')
        lines.append(f'<line x1="{x_low:.1f}" y1="{y+30}" x2="{x_low:.1f}" y2="{y+50}" class="ci"/>')
        lines.append(f'<line x1="{x_high:.1f}" y1="{y+30}" x2="{x_high:.1f}" y2="{y+50}" class="ci"/>')
        lines.append(f'<text x="{left+bar_width+10:.1f}" y="{y+47}" class="value">{mean:.3f}</text>')
    lines.append(f'<text x="{left+plot_width/2:.1f}" y="{height-20}" text-anchor="middle" class="label">Tile-macro F1 (95% tile bootstrap interval)</text>')
    lines.append("</svg>")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--data-root", type=Path, default=Path("data/direction2/ftw/rwanda"))
    parser.add_argument("--output-root", type=Path, default=Path("notebook_outputs/02_direction"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile_root = args.output_root / args.profile
    figures = args.output_root / "figures" / args.profile
    summary = pd.read_csv(profile_root / "test_metrics_summary.csv")
    render_metric_svg(summary, figures / "boundary_f1_comparison.svg")
    aoi_ids = selected_test_ids(args.output_root / "audit" / "tile_audit.csv")
    experiments = [
        "official_ftw_ccby_zero_shot",
        "fused_teacher_plus_rwanda_boundary_single_date",
        "fused_teacher_plus_rwanda_boundary_two_date",
    ]
    for experiment_id in experiments:
        render_montage(
            args.data_root,
            profile_root,
            experiment_id,
            aoi_ids,
            figures / f"{experiment_id}_montage.png",
        )
    manifest = {
        "profile": args.profile,
        "test_aoi_ids": aoi_ids,
        "figures": sorted(
            path.name
            for path in figures.iterdir()
            if path.is_file() and path.name != "FIGURE_MANIFEST.json"
        ),
    }
    (figures / "FIGURE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
