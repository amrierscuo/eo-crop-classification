"""Download the minimal official BreizhCrops Belle-Ile subset for Lane B."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tarfile

import requests


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "lane_b_pilot" / "source" / "breizhcrops"
FILES = {
    "belle-ile.tar.gz": "https://breizhcrops.s3.eu-central-1.amazonaws.com/2017/shp/belle-ile.tar.gz",
    "belle-ile.csv": "https://breizhcrops.s3.eu-central-1.amazonaws.com/2017/L2A/belle-ile.csv",
    "classmapping.csv": "https://breizhcrops.s3.eu-central-1.amazonaws.com/classmapping.csv",
}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = ROOT / name
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            digest = hashlib.sha256()
            with target.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)
        print(f"{name}\t{target.stat().st_size}\t{digest.hexdigest()}")

    geometry_dir = ROOT / "2017"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ROOT / "belle-ile.tar.gz", "r:gz") as archive:
        archive.extractall(geometry_dir, filter="data")
    print(f"extracted_geometry\t{geometry_dir}")


if __name__ == "__main__":
    main()
