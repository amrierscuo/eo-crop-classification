"""Download and verify the released CC-BY FTW three-class checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path


URL = "https://github.com/fieldsoftheworld/ftw-baselines/releases/download/v1/3_Class_CCBY_FTW_Pretrained.ckpt"
EXPECTED_BYTES = 204_471_122
EXPECTED_SHA256 = "d04671c498c181a2bca4b9c1a82fb8dcc93384eaf55841cb6672692f6fb21d3c"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(target: Path) -> Path:
    if target.exists() and target.stat().st_size == EXPECTED_BYTES:
        if sha256_file(target) == EXPECTED_SHA256:
            print(f"Verified existing checkpoint: {target}")
            return target
    if target.exists():
        preserved = target.with_suffix(target.suffix + ".incomplete")
        target.replace(preserved)
        print(f"Preserved invalid checkpoint as: {preserved}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 crop-direction2/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while block := response.read(8 * 1024 * 1024):
            output.write(block)
    if temporary.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f"Unexpected checkpoint size: {temporary.stat().st_size}")
    actual = sha256_file(temporary)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {actual}")
    os.replace(temporary, target)
    print(f"Verified SHA-256 {actual}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("models/direction2/3_Class_CCBY_FTW_Pretrained.ckpt"),
    )
    args = parser.parse_args()
    download(args.target)


if __name__ == "__main__":
    main()
