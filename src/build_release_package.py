"""Build the deterministic source manifest and optional project ZIP release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
IGNORED_DIRECTORY_NAMES = {"__pycache__", ".ipynb_checkpoints"}
IGNORED_TOP_LEVEL_DIRECTORIES = {"data", "models", "outputs"}
IGNORED_RELATIVE_PREFIXES = {
    "notebook_outputs/02_direction/smoke/",
    "notebook_outputs/02_direction/figures/smoke/",
    "notebook_outputs/02_direction/full/teacher_cache/",
    "notebook_outputs/02_direction/.mplconfig/",
    "notebook_outputs/02_direction/.mpl_lane_test/",
}
MANIFEST_NAME = "SOURCE_MANIFEST.csv"
MANIFEST_TEMPORARY_NAME = "SOURCE_MANIFEST.csv.tmp"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--project-root", type=Path, default=PROJECT)
    result.add_argument("--archive", type=Path)
    return result


def release_files(root: Path, include_manifest: bool) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in IGNORED_DIRECTORY_NAMES for part in relative.parts):
            continue
        relative_posix = relative.as_posix()
        if relative.parts[0] in IGNORED_TOP_LEVEL_DIRECTORIES:
            continue
        if any(relative_posix.startswith(prefix) for prefix in IGNORED_RELATIVE_PREFIXES):
            continue
        if relative_posix.startswith("notebook_outputs/02_direction/") and path.suffix.lower() == ".pt":
            continue
        if path.suffix.lower() == ".pyc":
            continue
        if relative_posix == MANIFEST_TEMPORARY_NAME:
            continue
        if not include_manifest and relative_posix == MANIFEST_NAME:
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.relative_to(root).as_posix())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_manifest(root: Path) -> Path:
    target = root / MANIFEST_NAME
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("Path", "Bytes", "SHA256"))
        for path in release_files(root, include_manifest=False):
            writer.writerow(
                (
                    path.relative_to(root).as_posix(),
                    path.stat().st_size,
                    sha256(path),
                )
            )
    temporary.replace(target)
    return target


def write_archive(root: Path, target: Path) -> Path:
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    prefix = root.name
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in release_files(root, include_manifest=True):
            relative = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo(f"{prefix}/{relative}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
    temporary.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root = args.project_root.resolve()
    if not (root / "README.md").is_file():
        raise FileNotFoundError(f"Not a project root: {root}")
    manifest = write_manifest(root)
    print(manifest)
    if args.archive is not None:
        archive = write_archive(root, args.archive)
        print(archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
