"""Build the deterministic SHA-256 manifest for public Git files."""

from __future__ import annotations

import csv
import hashlib
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "SOURCE_MANIFEST.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def public_paths() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    names = result.stdout.decode("utf-8").split("\0")
    paths = [PROJECT_ROOT / name for name in names if name and name != OUTPUT.name]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"Manifest inputs must be regular files: {missing[:5]}")
    return sorted(paths, key=lambda path: path.relative_to(PROJECT_ROOT).as_posix())


def main() -> None:
    paths = public_paths()
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Path", "Bytes", "SHA256"])
        for path in paths:
            writer.writerow(
                [
                    path.relative_to(PROJECT_ROOT).as_posix(),
                    path.stat().st_size,
                    sha256(path),
                ]
            )
    print(f"Wrote {OUTPUT.relative_to(PROJECT_ROOT)} with {len(paths)} records")


if __name__ == "__main__":
    main()
