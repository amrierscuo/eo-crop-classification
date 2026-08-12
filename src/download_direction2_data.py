"""Download and verify the public data used by research direction 2.

The default target is the open Fields of the World Rwanda archive.  Large files
are fetched with independent HTTP range requests because this is both resumable
and substantially more reliable than a single long request on slow links.

Planet NICFI imagery is deliberately not downloaded here: its participant
licence differs from the CC-BY-4.0 labels and Sentinel-2 derivative.  A separate
explicit acceptance step will be required before that branch is enabled.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


FTW_RWANDA_URL = (
    "https://data.source.coop/kerner-lab/fields-of-the-world-archive/rwanda.zip"
)
FTW_RWANDA_BYTES = 57_027_095
FTW_RWANDA_MD5 = "087ce56bbf06b32571ef27ff67bac43b"
USER_AGENT = "Mozilla/5.0 crop-direction2-research/1.0"


@dataclass(frozen=True)
class RangePart:
    index: int
    start: int
    end: int
    path: Path

    @property
    def size(self) -> int:
        return self.end - self.start + 1


def md5_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parts(total_bytes: int, chunk_bytes: int, part_dir: Path) -> list[RangePart]:
    if total_bytes <= 0 or chunk_bytes <= 0:
        raise ValueError("total_bytes and chunk_bytes must be positive")
    parts = []
    for index, start in enumerate(range(0, total_bytes, chunk_bytes)):
        end = min(total_bytes - 1, start + chunk_bytes - 1)
        parts.append(RangePart(index, start, end, part_dir / f"part-{index:04d}.bin"))
    return parts


def _download_part(url: str, part: RangePart, retries: int, timeout: float) -> Path:
    if part.path.exists() and part.path.stat().st_size == part.size:
        return part.path

    part.path.parent.mkdir(parents=True, exist_ok=True)
    temporary = part.path.with_suffix(".tmp")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        separator = "&" if "?" in url else "?"
        request_url = (
            f"{url}{separator}range_part={part.index:04d}&attempt={attempt}"
        )
        request = urllib.request.Request(
            request_url,
            headers={
                "User-Agent": USER_AGENT,
                "Range": f"bytes={part.start}-{part.end}",
                "Accept-Encoding": "identity",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"Server returned HTTP {response.status}; byte ranges are required"
                    )
                payload = response.read()
            if len(payload) != part.size:
                raise RuntimeError(
                    f"Part {part.index} has {len(payload)} bytes, expected {part.size}"
                )
            temporary.write_bytes(payload)
            os.replace(temporary, part.path)
            return part.path
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            last_error = exc
            if temporary.exists():
                temporary.unlink()
            if attempt < retries:
                time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"Failed part {part.index} after {retries} attempts") from last_error


def parallel_download(
    url: str,
    target: Path,
    expected_bytes: int,
    expected_md5: str,
    workers: int = 8,
    chunk_mib: int = 2,
    retries: int = 5,
    timeout: float = 90.0,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == expected_bytes:
        if md5_file(target) == expected_md5:
            print(f"Verified existing file: {target}")
            return target

    if target.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        preserved = target.with_name(f"{target.name}.{stamp}.incomplete")
        target.replace(preserved)
        print(f"Preserved incomplete download as: {preserved.name}")

    part_dir = target.parent / f".{target.name}.parts"
    parts = build_parts(expected_bytes, chunk_mib * 1024 * 1024, part_dir)
    print(
        f"Downloading {target.name}: {expected_bytes / 1024**2:.1f} MiB, "
        f"{len(parts)} resumable parts, {workers} workers"
    )
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_download_part, url, part, retries, timeout): part
            for part in parts
        }
        for future in concurrent.futures.as_completed(futures):
            part = futures[future]
            future.result()
            completed += 1
            print(f"  part {part.index + 1:02d}/{len(parts):02d} complete")

    assembling = target.with_suffix(target.suffix + ".assembling")
    with assembling.open("wb") as output:
        for part in parts:
            with part.path.open("rb") as stream:
                shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
    if assembling.stat().st_size != expected_bytes:
        raise RuntimeError("Assembled archive has an unexpected byte count")
    actual_md5 = md5_file(assembling)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch: expected {expected_md5}, found {actual_md5}")
    os.replace(assembling, target)
    shutil.rmtree(part_dir)
    print(f"Verified MD5 {actual_md5}")
    return target


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            resolved_member = (destination / member.filename).resolve()
            if resolved_destination not in resolved_member.parents and resolved_member != resolved_destination:
                raise RuntimeError(f"Unsafe ZIP member: {member.filename}")
        zipped.extractall(destination)


def validate_ftw_tree(root: Path) -> dict[str, object]:
    country = root / "rwanda"
    required = [
        country / "chips_rwanda.parquet",
        country / "s2_images" / "window_a",
        country / "s2_images" / "window_b",
        country / "label_masks" / "semantic_2class",
        country / "label_masks" / "semantic_3class",
        country / "label_masks" / "instance",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("Incomplete FTW extraction: " + "; ".join(missing))
    counts = {
        "window_a": len(list(required[1].glob("*.tif"))),
        "window_b": len(list(required[2].glob("*.tif"))),
        "semantic_2class": len(list(required[3].glob("*.tif"))),
        "semantic_3class": len(list(required[4].glob("*.tif"))),
        "instance": len(list(required[5].glob("*.tif"))),
    }
    if set(counts.values()) != {70}:
        raise RuntimeError(f"Expected 70 files in each FTW layer, found {counts}")
    return {"country": "rwanda", "chips": 70, "layer_counts": counts}


def write_manifest(archive: Path, extracted_root: Path, validation: dict[str, object]) -> Path:
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Fields of the World - Rwanda",
        "source_url": FTW_RWANDA_URL,
        "source_archive": str(archive.resolve()),
        "archive_bytes": archive.stat().st_size,
        "archive_md5": md5_file(archive),
        "archive_sha256": sha256_file(archive),
        "licence": "CC-BY-4.0",
        "raw_planet_imagery_included": False,
        "planet_note": (
            "Planet NICFI imagery requires its participant licence and is handled "
            "by a separate, opt-in branch; it must not be redistributed here."
        ),
        "validation": validation,
    }
    target = extracted_root.parent / "FTW_RWANDA_DATA_MANIFEST.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/direction2"),
        help="Direction-2 data directory relative to the project root.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=2)
    parser.add_argument("--download-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive = args.data_root / "ftw_archive" / "rwanda.zip"
    extracted_root = args.data_root / "ftw"
    archive = parallel_download(
        FTW_RWANDA_URL,
        archive,
        FTW_RWANDA_BYTES,
        FTW_RWANDA_MD5,
        workers=args.workers,
        chunk_mib=args.chunk_mib,
    )
    if args.download_only:
        return
    _safe_extract(archive, extracted_root / "rwanda")
    validation = validate_ftw_tree(extracted_root)
    manifest = write_manifest(archive, extracted_root, validation)
    print(json.dumps(validation, indent=2))
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
