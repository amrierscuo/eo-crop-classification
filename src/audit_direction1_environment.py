"""Record and verify the modern Direction 1 runtime."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import geopandas
import matplotlib
import numpy
import pandas
import rasterio
import sklearn
import torch
import torchgeo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "ENVIRONMENT_AUDIT.json"


def portable_path(value: str | None) -> str | None:
    if value is None:
        return None
    path = Path(value).resolve()
    for base, label in ((PROJECT_ROOT.resolve(), "<project>"), (Path(sys.prefix).resolve(), "<environment>")):
        try:
            relative = path.relative_to(base)
        except ValueError:
            continue
        return f"{label}/{relative.as_posix()}" if relative.parts else label
    return "<external>"


def main() -> int:
    errors: list[str] = []
    required_environment = [
        "GDAL_DATA",
        "PROJ_DATA",
        "MPLCONFIGDIR",
        "JUPYTER_CONFIG_DIR",
        "JUPYTER_RUNTIME_DIR",
        "IPYTHONDIR",
        "HF_HOME",
        "TORCH_HOME",
    ]
    environment_paths = {name: os.environ.get(name) for name in required_environment}
    for name, value in environment_paths.items():
        if not value or not Path(value).exists():
            errors.append(f"{name} is missing or does not exist")

    cuda_available = torch.cuda.is_available()
    cuda_result = None
    if cuda_available:
        tensor = torch.ones((512, 512), device="cuda")
        cuda_result = float((tensor @ tensor).mean().cpu())
    else:
        errors.append("CUDA is unavailable")

    record = {
        "audit_version": 1,
        "status": "verified" if not errors else "invalid",
        "platform": platform.platform(),
        "python": sys.version,
        "packages": {
            "torch": torch.__version__,
            "torchgeo": torchgeo.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "geopandas": geopandas.__version__,
            "rasterio": rasterio.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "cuda": {
            "available": cuda_available,
            "device": torch.cuda.get_device_name(0) if cuda_available else None,
            "device_count": torch.cuda.device_count(),
            "test_result": cuda_result,
        },
        "environment_paths": {name: portable_path(value) for name, value in environment_paths.items()},
        "errors": errors,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "output": str(OUTPUT), "errors": errors}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
