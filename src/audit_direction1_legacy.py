"""Exercise the frozen multiview repository in its historical runtime.

The upstream checkout is intentionally read-only. This audit records working
imports, a real PASTIS100 GeoJSON read, CUDA execution, and small encoder
forwards. A known GRU unpacking defect is captured rather than patched here.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import geopandas
import h5py
import matplotlib
import numpy
import pandas
import pytorch_lightning
import rasterio
import sklearn
import torch
import torchmetrics
import xarray
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "MultiviewCropClassification"
PASTIS_METADATA = PROJECT_ROOT / "data" / "direction1" / "pastis100" / "PASTIS-R" / "metadata.geojson"
OUTPUT = PROJECT_ROOT / "notebook_outputs" / "01_direction" / "setup" / "LEGACY_TUTORIAL_AUDIT.json"


def portable(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def main() -> int:
    errors: list[str] = []
    sys.path.insert(0, str(UPSTREAM_ROOT))

    imported_modules: list[str] = []
    try:
        import src.datasets.utils  # noqa: F401
        import src.training.learn_pipeline  # noqa: F401
        from src.models.encoders import EncoderMLP, EncoderRNN

        imported_modules = [
            "src.datasets.utils",
            "src.training.learn_pipeline",
            "src.models.encoders",
        ]
    except Exception as exc:
        errors.append(f"upstream import failed: {type(exc).__name__}: {exc}")
        EncoderMLP = EncoderRNN = None

    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if pip_check.returncode:
        errors.append(f"pip check failed: {pip_check.stdout.strip() or pip_check.stderr.strip()}")

    config_path = UPSTREAM_ROOT / "config" / "multiview_ex.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    feature_rows = None
    if PASTIS_METADATA.is_file():
        feature_rows = len(geopandas.read_file(PASTIS_METADATA))
        if feature_rows != 100:
            errors.append(f"PASTIS100 metadata has {feature_rows} rows instead of 100")
    else:
        errors.append("PASTIS100 metadata is missing")

    cuda = {"available": torch.cuda.is_available(), "device": None, "test_result": None}
    if cuda["available"]:
        cuda["device"] = torch.cuda.get_device_name(0)
        tensor = torch.ones((128, 128), device="cuda")
        cuda["test_result"] = float((tensor @ tensor).mean().cpu())
    else:
        errors.append("CUDA is unavailable")

    forwards: dict[str, dict[str, object]] = {}
    if EncoderMLP is not None and EncoderRNN is not None:
        cases = {
            "mlp": (EncoderMLP(8, 4), torch.randn(2, 4)),
            "lstm": (EncoderRNN(8, 4, unit_type="lstm"), torch.randn(2, 3, 4)),
            "gru": (EncoderRNN(8, 4, unit_type="gru"), torch.randn(2, 3, 4)),
        }
        for name, (model, inputs) in cases.items():
            try:
                output = model(inputs)
                forwards[name] = {"status": "passed", "output_shape": list(output.shape)}
            except Exception as exc:
                forwards[name] = {
                    "status": "known_upstream_defect" if name == "gru" else "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if name != "gru":
                    errors.append(f"{name} forward failed: {type(exc).__name__}: {exc}")

    known_defects = []
    if forwards.get("gru", {}).get("status") == "known_upstream_defect":
        known_defects.append(
            {
                "id": "legacy_encoder_rnn_gru_unpacking",
                "file": "external/MultiviewCropClassification/src/models/encoders.py",
                "impact": "The published example config selects GRU encoders, but EncoderRNN.forward unpacks the GRU state as if it were an LSTM tuple.",
                "policy": "Keep the frozen checkout unchanged; implement and test the correction in the new Direction 1 code.",
            }
        )
    elif "gru" in forwards:
        errors.append("Expected legacy GRU behavior changed; review the frozen commit")

    status = "invalid" if errors else ("verified_with_known_upstream_defect" if known_defects else "verified")
    record = {
        "audit_version": 1,
        "status": status,
        "platform": platform.platform(),
        "python": sys.version,
        "packages": {
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "pytorch_lightning": pytorch_lightning.__version__,
            "torchmetrics": torchmetrics.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "geopandas": geopandas.__version__,
            "rasterio": rasterio.__version__,
            "scikit_learn": sklearn.__version__,
            "xarray": xarray.__version__,
            "h5py": h5py.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "upstream": {
            "root": portable(UPSTREAM_ROOT),
            "config": portable(config_path),
            "configured_views": config["view_names"],
            "configured_encoder_types": {
                name: values["model_type"] for name, values in config["architecture"]["encoders"].items()
            },
            "imports": imported_modules,
        },
        "pastis100": {"metadata": portable(PASTIS_METADATA), "feature_rows": feature_rows},
        "cuda": cuda,
        "encoder_forwards": forwards,
        "pip_check": {
            "returncode": pip_check.returncode,
            "output": (pip_check.stdout.strip() or pip_check.stderr.strip()),
        },
        "known_upstream_defects": known_defects,
        "errors": errors,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "output": str(OUTPUT), "errors": errors}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

