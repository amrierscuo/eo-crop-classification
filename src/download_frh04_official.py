"""Download official FRH04 2017 parcel geometry, L2A index and class mapping."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

import requests


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "lane_b_external" / "source" / "breizhcrops"
FILES = {
    "frh04.tar.gz": "https://breizhcrops.s3.eu-central-1.amazonaws.com/2017/shp/frh04.tar.gz",
    "frh04.csv": "https://breizhcrops.s3.eu-central-1.amazonaws.com/2017/L2A/frh04.csv",
    "classmapping.csv": "https://breizhcrops.s3.eu-central-1.amazonaws.com/classmapping.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in FILES.items():
        target = ROOT / name
        with requests.get(url, stream=True, timeout=300) as response:
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        records.append(
            {
                "file": name,
                "url": url,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
            }
        )
        print(f"DOWNLOADED {name} {target.stat().st_size} bytes", flush=True)

    geometry_dir = ROOT / "2017"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ROOT / "frh04.tar.gz", "r:gz") as archive:
        archive.extractall(geometry_dir, filter="data")
    shapefiles = sorted(str(path.relative_to(ROOT)) for path in geometry_dir.rglob("*.shp"))
    if not shapefiles:
        raise RuntimeError("FRH04 archive did not contain a shapefile.")
    manifest = {
        "status": "completed",
        "source": "official BreizhCrops S3 URLs declared by dl4sits/BreizhCrops",
        "year": 2017,
        "region": "frh04",
        "processing_level": "L2A index",
        "files": records,
        "extracted_shapefiles": shapefiles,
    }
    manifest_path = ROOT / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
