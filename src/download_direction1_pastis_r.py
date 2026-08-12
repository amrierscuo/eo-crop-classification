"""Resumably download, verify, and extract the official full PASTIS-R archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "direction1" / "pastis_r"
DEFAULT_STATUS = (
    PROJECT_ROOT
    / "notebook_outputs"
    / "01_direction"
    / "full_download"
    / "PASTIS_R_DOWNLOAD_STATUS.json"
)
OFFICIAL_URL = "https://zenodo.org/records/5735646/files/PASTIS-R.zip?download=1"
EXPECTED_MD5 = "4887513d6c2d2b07fa935d325bd53e09"
MINIMUM_ARCHIVE_BYTES = 50_000_000_000
CHUNK_BYTES = 8 * 1024 * 1024
STATUS_INTERVAL_BYTES = 512 * 1024 * 1024
MAX_TRANSPORT_RETRIES = 100
RETRY_DELAY_SECONDS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true")
    mode.add_argument("--extract-only", action="store_true")
    mode.add_argument("--status", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def available_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return int(shutil.disk_usage(path).free)


def human_gib(value: int | float) -> float:
    return round(float(value) / (1024**3), 3)


def remote_size(session: requests.Session) -> int:
    response = session.get(
        OFFICIAL_URL,
        headers={"Range": "bytes=0-0"},
        stream=True,
        timeout=(30, 120),
        allow_redirects=True,
    )
    try:
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            return int(content_range.rsplit("/", 1)[1])
        length = response.headers.get("Content-Length")
        if length and int(length) >= MINIMUM_ARCHIVE_BYTES:
            return int(length)
        raise RuntimeError(
            f"Official server did not expose a valid archive size: "
            f"status={response.status_code}, Content-Range={content_range!r}, Content-Length={length!r}"
        )
    finally:
        response.close()


def md5_file(path: Path, status_file: Path, state: dict[str, Any]) -> str:
    digest = hashlib.md5()  # noqa: S324 - required by the official published checksum
    processed = 0
    next_status = STATUS_INTERVAL_BYTES
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(block)
            processed += len(block)
            if processed >= next_status:
                state.update(
                    phase="verifying_md5",
                    verified_bytes=processed,
                    verified_gib=human_gib(processed),
                    updated_utc=utc_now(),
                )
                write_status(status_file, state)
                next_status += STATUS_INTERVAL_BYTES
    return digest.hexdigest()


def download_archive(root: Path, status_file: Path, state: dict[str, Any]) -> Path:
    archive = root / "PASTIS-R.zip"
    partial = root / "PASTIS-R.zip.part"
    root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "eo-crop-transferability-research/1.0"})
    total = remote_size(session)
    if total < MINIMUM_ARCHIVE_BYTES:
        raise RuntimeError(f"Remote object is unexpectedly small: {total} bytes")
    state.update(
        source_url=OFFICIAL_URL,
        official_record="https://zenodo.org/records/5735646",
        expected_md5=EXPECTED_MD5,
        remote_bytes=total,
        remote_gib=human_gib(total),
    )

    if archive.is_file() and archive.stat().st_size == total:
        state.update(phase="archive_present", downloaded_bytes=total, updated_utc=utc_now())
        write_status(status_file, state)
    else:
        if archive.exists():
            raise RuntimeError(
                f"Existing archive has the wrong size and was left untouched: {archive} "
                f"({archive.stat().st_size} != {total})"
            )
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset > total:
            raise RuntimeError(f"Partial archive is larger than the official object: {partial}")
        required = total - offset
        free = available_bytes(root)
        if free < required + 5 * 1024**3:
            raise RuntimeError(
                f"Insufficient free space for archive: free={human_gib(free)} GiB, "
                f"remaining={human_gib(required)} GiB"
            )
        downloaded = offset
        next_status = downloaded + STATUS_INTERVAL_BYTES
        retry_count = 0
        state.update(
            phase="downloading",
            partial_path=str(partial),
            downloaded_bytes=downloaded,
            downloaded_gib=human_gib(downloaded),
            progress_fraction=downloaded / total,
            started_or_resumed_utc=utc_now(),
            transport_retries=retry_count,
            updated_utc=utc_now(),
        )
        write_status(status_file, state)
        while downloaded < total:
            request_offset = downloaded
            headers = {"Range": f"bytes={request_offset}-"} if request_offset else {}
            response = None
            try:
                response = session.get(
                    OFFICIAL_URL,
                    headers=headers,
                    stream=True,
                    timeout=(30, 300),
                    allow_redirects=True,
                )
                response.raise_for_status()
                if request_offset:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not content_range.startswith(
                        f"bytes {request_offset}-"
                    ):
                        raise RuntimeError(
                            "Official server returned an invalid Range response; the existing "
                            f"partial file was preserved (status={response.status_code}, "
                            f"Content-Range={content_range!r})."
                        )
                mode = "ab" if request_offset else "wb"
                with partial.open(mode) as stream:
                    for block in response.iter_content(chunk_size=CHUNK_BYTES):
                        if not block:
                            continue
                        stream.write(block)
                        downloaded += len(block)
                        if downloaded >= next_status:
                            state.update(
                                phase="downloading",
                                downloaded_bytes=downloaded,
                                downloaded_gib=human_gib(downloaded),
                                progress_fraction=downloaded / total,
                                transport_retries=retry_count,
                                updated_utc=utc_now(),
                            )
                            write_status(status_file, state)
                            print(
                                f"download {human_gib(downloaded):.3f}/{human_gib(total):.3f} GiB "
                                f"({100 * downloaded / total:.2f}%)",
                                flush=True,
                            )
                            next_status += STATUS_INTERVAL_BYTES
            except requests.RequestException as error:
                retry_count += 1
                state.update(
                    phase="transport_retry_wait",
                    downloaded_bytes=downloaded,
                    downloaded_gib=human_gib(downloaded),
                    progress_fraction=downloaded / total,
                    transport_retries=retry_count,
                    last_transport_error=f"{type(error).__name__}: {error}",
                    updated_utc=utc_now(),
                )
                write_status(status_file, state)
                if retry_count > MAX_TRANSPORT_RETRIES:
                    raise RuntimeError(
                        f"Exceeded {MAX_TRANSPORT_RETRIES} transport retries"
                    ) from error
                print(
                    f"transport retry {retry_count}/{MAX_TRANSPORT_RETRIES} "
                    f"from byte {downloaded}",
                    flush=True,
                )
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            finally:
                if response is not None:
                    response.close()
            if downloaded < total:
                retry_count += 1
                state.update(
                    phase="transport_retry_wait",
                    downloaded_bytes=downloaded,
                    downloaded_gib=human_gib(downloaded),
                    progress_fraction=downloaded / total,
                    transport_retries=retry_count,
                    last_transport_error="Response ended before the declared remote size",
                    updated_utc=utc_now(),
                )
                write_status(status_file, state)
                if retry_count > MAX_TRANSPORT_RETRIES:
                    raise RuntimeError(
                        f"Exceeded {MAX_TRANSPORT_RETRIES} incomplete-response retries"
                    )
                time.sleep(RETRY_DELAY_SECONDS)
        if partial.stat().st_size != total:
            raise RuntimeError(
                f"Incomplete response: downloaded={partial.stat().st_size}, expected={total}"
            )
        os.replace(partial, archive)

    actual_md5 = md5_file(archive, status_file, state)
    if actual_md5 != EXPECTED_MD5:
        state.update(phase="checksum_failed", actual_md5=actual_md5, updated_utc=utc_now())
        write_status(status_file, state)
        raise RuntimeError(f"MD5 mismatch: {actual_md5} != {EXPECTED_MD5}")
    state.update(
        phase="archive_verified",
        archive_path=str(archive),
        archive_bytes=archive.stat().st_size,
        actual_md5=actual_md5,
        updated_utc=utc_now(),
    )
    write_status(status_file, state)
    return archive


def safe_destination(root: Path, member_name: str) -> Path:
    destination = (root / member_name).resolve()
    destination.relative_to(root.resolve())
    return destination


def extract_archive(archive: Path, root: Path, status_file: Path, state: dict[str, Any]) -> Path:
    with zipfile.ZipFile(archive) as bundle:
        files = [item for item in bundle.infolist() if not item.is_dir()]
        total_uncompressed = sum(int(item.file_size) for item in files)
        already_present = 0
        for item in files:
            destination = safe_destination(root, item.filename)
            if destination.is_file() and destination.stat().st_size == item.file_size:
                already_present += item.file_size
        remaining = total_uncompressed - already_present
        free = available_bytes(root)
        if free < remaining + 10 * 1024**3:
            raise RuntimeError(
                f"Insufficient free space for extraction: free={human_gib(free)} GiB, "
                f"remaining_uncompressed={human_gib(remaining)} GiB"
            )
        state.update(
            phase="extracting",
            zip_members=len(files),
            uncompressed_bytes=total_uncompressed,
            uncompressed_gib=human_gib(total_uncompressed),
            extracted_bytes=already_present,
            updated_utc=utc_now(),
        )
        write_status(status_file, state)
        processed = already_present
        next_status = processed + STATUS_INTERVAL_BYTES
        for position, item in enumerate(files, start=1):
            destination = safe_destination(root, item.filename)
            if destination.is_file() and destination.stat().st_size == item.file_size:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".extracting.part")
            with bundle.open(item) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=CHUNK_BYTES)
            if temporary.stat().st_size != item.file_size:
                raise RuntimeError(f"Extracted size mismatch for {item.filename}")
            os.replace(temporary, destination)
            processed += item.file_size
            if processed >= next_status:
                state.update(
                    extracted_bytes=processed,
                    extracted_gib=human_gib(processed),
                    extracted_members=position,
                    updated_utc=utc_now(),
                )
                write_status(status_file, state)
                print(
                    f"extract {human_gib(processed):.3f}/{human_gib(total_uncompressed):.3f} GiB",
                    flush=True,
                )
                next_status += STATUS_INTERVAL_BYTES
    extracted_root = root / "PASTIS-R"
    metadata = extracted_root / "metadata.geojson"
    required_directories = (
        "DATA_S2",
        "DATA_S1A",
        "DATA_S1D",
        "ANNOTATIONS",
        "INSTANCE_ANNOTATIONS",
    )
    missing = [name for name in required_directories if not (extracted_root / name).is_dir()]
    if not metadata.is_file() or missing:
        raise RuntimeError(f"Extracted dataset contract failed; missing directories={missing}")
    state.update(
        phase="complete",
        status="verified",
        extracted_root=str(extracted_root),
        metadata_path=str(metadata),
        extracted_bytes=total_uncompressed,
        extracted_gib=human_gib(total_uncompressed),
        extracted_members=len(files),
        completed_utc=utc_now(),
        updated_utc=utc_now(),
    )
    write_status(status_file, state)
    return extracted_root


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    status_file = args.status_file.resolve()
    if args.status:
        if status_file.is_file():
            print(status_file.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"status": "not_started", "status_file": str(status_file)}, indent=2))
        return
    if args.extract_only and status_file.is_file():
        state = json.loads(status_file.read_text(encoding="utf-8"))
        state.update(status="in_progress", updated_utc=utc_now())
    else:
        state = {
            "audit_version": 1,
            "dataset": "PASTIS-R",
            "status": "in_progress",
            "root": str(root),
            "source_record": "10.5281/zenodo.5735646",
            "updated_utc": utc_now(),
        }
    write_status(status_file, state)
    started = time.monotonic()
    try:
        archive = root / "PASTIS-R.zip"
        if not args.extract_only:
            archive = download_archive(root, status_file, state)
        elif not archive.is_file():
            raise FileNotFoundError(f"Verified archive is required for --extract-only: {archive}")
        elif state.get("actual_md5") != EXPECTED_MD5:
            actual_md5 = md5_file(archive, status_file, state)
            if actual_md5 != EXPECTED_MD5:
                raise RuntimeError(f"MD5 mismatch: {actual_md5} != {EXPECTED_MD5}")
            state.update(
                phase="archive_verified",
                archive_path=str(archive),
                archive_bytes=archive.stat().st_size,
                expected_md5=EXPECTED_MD5,
                actual_md5=actual_md5,
                updated_utc=utc_now(),
            )
            write_status(status_file, state)
        if not args.download_only:
            extract_archive(archive, root, status_file, state)
        elif state.get("phase") == "archive_verified":
            state.update(status="archive_verified", elapsed_seconds=time.monotonic() - started)
            write_status(status_file, state)
        print(json.dumps(state, indent=2), flush=True)
    except Exception as error:
        state.update(
            status="failed",
            phase=state.get("phase", "failed"),
            error=f"{type(error).__name__}: {error}",
            updated_utc=utc_now(),
        )
        write_status(status_file, state)
        raise


if __name__ == "__main__":
    main()
