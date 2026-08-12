"""Build the deterministic SHA-256 manifest for public Git files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "SOURCE_MANIFEST.csv"


def public_names() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    names = result.stdout.decode("utf-8").split("\0")
    return sorted(name for name in names if name and name != OUTPUT.name)


def index_blobs(names: list[str]):
    """Yield canonical bytes from the Git index, independent of checkout EOLs."""
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=PROJECT_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        for name in names:
            process.stdin.write(f":{name}\n".encode("utf-8"))
            process.stdin.flush()
            header = process.stdout.readline().decode("ascii").strip().split()
            if len(header) != 3 or header[1] != "blob":
                raise RuntimeError(f"Unable to read indexed blob {name!r}: {header}")
            size = int(header[2])
            payload = process.stdout.read(size)
            if len(payload) != size or process.stdout.read(1) != b"\n":
                raise RuntimeError(f"Truncated indexed blob {name!r}")
            yield name, payload
    finally:
        process.stdin.close()
        return_code = process.wait(timeout=30)
        if return_code:
            raise RuntimeError(f"git cat-file exited with {return_code}")


def render_manifest() -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["Path", "Bytes", "SHA256"])
    for name, payload in index_blobs(public_names()):
        writer.writerow([name, len(payload), hashlib.sha256(payload).hexdigest().upper()])
    return buffer.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = render_manifest()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != payload:
            raise SystemExit("SOURCE_MANIFEST.csv does not match the canonical Git index")
        print(f"Verified {OUTPUT.relative_to(PROJECT_ROOT)}")
        return
    OUTPUT.write_bytes(payload)
    print(f"Wrote {OUTPUT.relative_to(PROJECT_ROOT)} with {len(public_names())} records")


if __name__ == "__main__":
    main()
