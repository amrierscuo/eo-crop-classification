"""Download, checksum, inspect, and visualize the official TorchGeo PASTIS100 subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchgeo.datasets import PASTIS100


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis100"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "PASTIS100_AUDIT.json"
DEFAULT_FIGURE = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "pastis100_tutorial_sample.png"
EXPECTED_MD5 = "6b4a428bd27cdbc2abda44973ba42892"


def file_hash(path: Path, algorithm: str, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_record(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "minimum": float(tensor.min()),
        "maximum": float(tensor.max()),
        "finite": bool(torch.isfinite(tensor).all()),
    }


def render_tutorial(sample: dict[str, torch.Tensor], output: Path) -> None:
    image = sample["image"].numpy()
    mask = sample["mask"].numpy()
    indices = [0, len(image) // 2, len(image) - 1]
    figure, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    for axis, index in zip(axes[:3], indices, strict=True):
        rgb = np.moveaxis(image[index, [2, 1, 0]], 0, -1) / 5000.0
        axis.imshow(np.clip(rgb, 0, 1))
        axis.set_title(f"Sentinel-2 t={index}")
        axis.axis("off")
    axes[3].imshow(mask, vmin=0, vmax=19, cmap="tab20", interpolation="nearest")
    axes[3].set_title("Crop semantic mask")
    axes[3].axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Require the already extracted dataset and never access the network.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    print("[1/9] Verify and open S2 semantic data", flush=True)
    s2_semantic = PASTIS100(
        root=args.root,
        bands="s2",
        mode="semantic",
        download=not args.no_download,
        checksum=True,
    )
    print("[2/9] Open S2 instance data", flush=True)
    s2_instance = PASTIS100(root=args.root, bands="s2", mode="instance", download=False, checksum=True)
    print("[3/9] Open S1 ascending and descending data", flush=True)
    s1a_semantic = PASTIS100(root=args.root, bands="s1a", mode="semantic", download=False, checksum=True)
    s1d_semantic = PASTIS100(root=args.root, bands="s1d", mode="semantic", download=False, checksum=True)

    datasets = {
        "s2_semantic": s2_semantic,
        "s2_instance": s2_instance,
        "s1a_semantic": s1a_semantic,
        "s1d_semantic": s1d_semantic,
    }
    lengths = {name: len(dataset) for name, dataset in datasets.items()}
    if set(lengths.values()) != {100}:
        raise RuntimeError(f"Expected 100 samples for every view, got {lengths}")

    print("[4/9] Load one sample from every view", flush=True)
    sample_s2 = s2_semantic[0]
    sample_instance = s2_instance[0]
    sample_s1a = s1a_semantic[0]
    sample_s1d = s1d_semantic[0]
    print("[5/9] Render tutorial figure", flush=True)
    render_tutorial(sample_s2, args.figure)

    archive = args.root / PASTIS100.filename
    extracted = args.root / PASTIS100.directory
    print("[6/9] Read metadata and inventory extracted files", flush=True)
    metadata = gpd.read_file(extracted / "metadata.geojson")
    files = [path for path in extracted.rglob("*") if path.is_file()]
    missing_by_view = {
        view: sum(not Path(record[view]).is_file() for record in s2_semantic.files)
        for view in ("s2", "s1a", "s1d", "semantic", "instance")
    }
    print("[7/9] Compute archive MD5", flush=True)
    md5 = file_hash(archive, "md5")
    print("[8/9] Compute archive SHA-256", flush=True)
    sha256 = file_hash(archive, "sha256")
    record = {
        "audit_version": 1,
        "status": "verified" if md5 == EXPECTED_MD5 and not any(missing_by_view.values()) else "invalid",
        "dataset": "PASTIS100",
        "source_url": PASTIS100.url,
        "root": args.root.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "archive": {
            "path": archive.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
            "bytes": archive.stat().st_size,
            "expected_md5": EXPECTED_MD5,
            "actual_md5": md5,
            "sha256": sha256,
        },
        "extracted": {
            "directory": extracted.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
            "file_count": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "missing_by_view": missing_by_view,
        },
        "lengths": lengths,
        "metadata": {
            "rows": len(metadata),
            "fold_counts": {str(int(key)): int(value) for key, value in metadata["Fold"].value_counts().sort_index().items()},
            "columns": list(metadata.columns),
        },
        "sample_zero": {
            "s2": tensor_record(sample_s2["image"]),
            "s1a": tensor_record(sample_s1a["image"]),
            "s1d": tensor_record(sample_s1d["image"]),
            "semantic_mask": tensor_record(sample_s2["mask"]),
            "semantic_classes": [int(value) for value in torch.unique(sample_s2["mask"])],
            "instance_masks": tensor_record(sample_instance["mask"]),
            "instance_labels": [int(value) for value in sample_instance["label"]],
            "instance_boxes": tensor_record(sample_instance["bbox_xyxy"]),
        },
        "tutorial_figure": args.figure.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
    }
    print("[9/9] Write deterministic audit", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "lengths": lengths, "output": str(args.output), "figure": str(args.figure)}, indent=2))
    return 0 if record["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
