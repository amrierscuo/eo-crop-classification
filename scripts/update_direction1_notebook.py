"""Promote the Direction 1 notebook to the validated empirical-fallback stage."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNRUN = PROJECT_ROOT / "notebooks" / "01_Integrated_Crop_Classification_UNRUN.ipynb"
RUNNED = PROJECT_ROOT / "notebooks" / "01_Integrated_Crop_Classification_RUNNED.ipynb"


INTRO = """# Direction 1 — integrated geometry, grid and multi-view crop classification

**Executable research notebook · PASTIS-R bridge · empirical-geometry stage**

The paper question is: **how much do parcel geometry, raster reprojection/resampling and
multi-sensor representation affect downstream crop classification, separately and through
interactions?**

The frozen experiment joins the completed upstream directions on common PASTIS-R support:

1. reference geometry plus three explicitly labelled Rwanda-calibrated empirical conditions;
2. native and Lambert-93 round-trip grids with nearest/bilinear continuous resampling;
3. S2-only, S1-only, input-fusion and feature-fusion crop models;
4. official five folds and primary spatial blocks of 1 km and 5 km (2 km sensitivity).

This executable stage verifies every input, preserves the failed direct zero-shot gate as a
secondary domain-transfer result, and validates the declared empirical fallback with
leave-one-Rwanda-tile-out simulation and all 100 PASTIS100 patches. It does not manufacture
crop-classification results. The 53.7 GB full PASTIS-R download is authorized only by the
two frozen fallback gates and remains a separate explicit step.

Official sources: [PASTIS](https://github.com/VSainteuf/pastis-benchmark),
[TorchGeo PASTIS100](https://docs.torchgeo.org/en/stable/api/datasets.html),
[U-TAE/PAPs](https://github.com/VSainteuf/utae-paps),
[Fields of the World](https://fieldsofthe.world/) and
[CropHarvest](https://github.com/nasaharvest/cropharvest).
"""


BOOTSTRAP = """from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from IPython.display import Image, Markdown, display

RUN_STAGE = os.environ.get("CROP_DIRECTION1_STAGE", "fallback").strip().lower()
GATE_PROFILE = os.environ.get("CROP_DIRECTION1_GATE_PROFILE", "full").strip().lower()
RERUN_DIRECT_GATE = os.environ.get("CROP_DIRECTION1_RERUN_DIRECT_GATE", "0") == "1"
RERUN_FALLBACK = os.environ.get("CROP_DIRECTION1_RERUN_FALLBACK", "0") == "1"
if RUN_STAGE != "fallback":
    raise ValueError("CROP_DIRECTION1_STAGE must be 'fallback' at this checkpoint.")
if GATE_PROFILE not in {"smoke", "full"}:
    raise ValueError("CROP_DIRECTION1_GATE_PROFILE must be 'smoke' or 'full'.")

def locate_project_root(start: Path) -> Path:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if (candidate / "configs/direction1_integrated_pastisr.json").is_file():
            return candidate
    raise FileNotFoundError("Could not locate crop_recovered_project root.")

PROJECT_ROOT = locate_project_root(Path.cwd())
CONFIG_PATH = PROJECT_ROOT / "configs/direction1_integrated_pastisr.json"
SETUP_ROOT = PROJECT_ROOT / "notebook_outputs/01_direction/setup"
GATE_ROOT = PROJECT_ROOT / "notebook_outputs/01_direction/viability_gate" / GATE_PROFILE
FALLBACK_ROOT = PROJECT_ROOT / "notebook_outputs/01_direction/empirical_fallback" / GATE_PROFILE
PYTHON = Path(sys.executable).resolve()

local_runtime = {
    "MPLCONFIGDIR": PROJECT_ROOT / "notebook_outputs/01_direction/.mplconfig",
    "JUPYTER_CONFIG_DIR": PROJECT_ROOT / "notebook_outputs/01_direction/.jupyter",
    "JUPYTER_RUNTIME_DIR": PROJECT_ROOT / "notebook_outputs/01_direction/.jupyter_runtime",
    "IPYTHONDIR": PROJECT_ROOT / "notebook_outputs/01_direction/.ipython",
    "HF_HOME": PROJECT_ROOT / "work/cache/huggingface",
    "TORCH_HOME": PROJECT_ROOT / "work/cache/torch",
}
for name, path in local_runtime.items():
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
proj_data = Path(sys.prefix) / "Library/share/proj"
gdal_data = Path(sys.prefix) / "Library/share/gdal"
os.environ["PROJ_DATA"] = str(proj_data)
os.environ["PROJ_LIB"] = str(proj_data)
os.environ["GDAL_DATA"] = str(gdal_data)

def run_command(arguments: list[str], timeout: int = 600) -> str:
    completed = subprocess.run(
        arguments,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )
    return "\\n".join(
        part for part in (completed.stdout.strip(), completed.stderr.strip()) if part
    )

runtime = {
    "stage": RUN_STAGE,
    "gate profile": GATE_PROFILE,
    "rerun direct gate": RERUN_DIRECT_GATE,
    "rerun fallback": RERUN_FALLBACK,
    "project": str(PROJECT_ROOT),
    "python": sys.version.replace("\\n", " "),
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
if not runtime["cuda"]:
    raise RuntimeError("Direction 1 bootstrap requires the validated CUDA environment.")
display(pd.Series(runtime, name="value").to_frame())
"""


GUARDS = """commands = [
    [str(PYTHON), "src/audit_direction1_environment.py"],
    [str(PYTHON), "src/download_direction1_pastis100.py", "--no-download"],
    [str(PYTHON), "src/audit_direction1_upstream_weights.py"],
    [str(PYTHON), "src/validate_direction1_setup.py", "--require-smoke-data"],
]
command_log = []
for command in commands:
    output = run_command(command, timeout=600)
    command_log.append({"command": " ".join(command[1:]), "last_line": output.splitlines()[-1]})
display(pd.DataFrame(command_log))

environment_audit = json.loads((SETUP_ROOT / "ENVIRONMENT_AUDIT.json").read_text())
input_audit = json.loads((SETUP_ROOT / "INPUT_AUDIT.json").read_text())
assert environment_audit["status"] == "verified"
assert input_audit["status"] in {
    "fallback_authorized_for_primary_experiment",
    "fallback_required",
    "ready_for_viability_gate",
}
assert not input_audit["errors"]
"""


DESIGN = """config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
protocol = config["frozen_protocol"]
fallback_protocol = config["viability_gate"]["fallback_protocol"]

design = pd.DataFrame(
    [
        {"factor": "geometry_direct_secondary", "condition": item["id"]}
        for item in protocol["geometry_conditions"]
    ]
    + [
        {"factor": "geometry_primary_empirical", "condition": item["id"]}
        for item in fallback_protocol["authorized_output_conditions"]
    ]
    + [
        {"factor": "grid", "condition": item["id"]}
        for item in protocol["grid_conditions"]
    ]
    + [
        {"factor": "view", "condition": item["id"]}
        for item in protocol["view_conditions"]
    ]
)
display(design)
display(pd.Series({
    "primary blocks (m)": protocol["spatial_blocks"]["primary_metres"],
    "sensitivity blocks (m)": protocol["spatial_blocks"]["secondary_sensitivity_metres"],
    "official folds": 5,
    "primary dataset": config["datasets"]["primary"]["id"],
    "viability dataset": config["datasets"]["smoke"]["id"],
    "fallback status": fallback_protocol["status"],
}, name="frozen value").to_frame())
"""


DIRECT_MARKDOWN = """## 6. Direct geometry viability gate — preserved secondary evidence

The direct zero-shot outputs are not discarded. Their frozen 100-patch result documents
the Rwanda-to-France domain shift. Re-execution is opt-in because it is GPU-intensive;
the canonical manifest and metrics are always verified and displayed.
"""


DIRECT_CODE = """adapter = config["direction2_adapter"]
model_contract = json.loads(
    (PROJECT_ROOT / "notebook_outputs/02_direction/full/DIRECTION1_MODEL_CONTRACT.json").read_text()
)
gate = config["viability_gate"]
gate_contract = {
    "status": adapter["status"],
    "PASTIS band order": adapter["pastis_s2_band_order"],
    "model band order": adapter["model_band_order"],
    "reflectance divisor": adapter["reflectance_divisor"],
    "temporal quality policy": adapter["temporal_quality_policy"],
    "model IDs": [model["id"] for model in model_contract["models"]],
    "decision rule": gate["decision_rule"],
    "fallback": gate["fallback"],
}
display(pd.Series(gate_contract, name="frozen value").to_frame())
assert input_audit["datasets"]["smoke"]["available"]

if RERUN_DIRECT_GATE:
    print(run_command([
        str(PYTHON),
        "src/run_direction1_viability_gate.py",
        "--profile", GATE_PROFILE,
        "--batch-size", "4",
    ], timeout=1800))

gate_summary = pd.read_csv(GATE_ROOT / "METRICS_SUMMARY.csv")
gate_area = pd.read_csv(GATE_ROOT / "AREA_STRATIFIED_FAILURES.csv")
gate_decision = json.loads((GATE_ROOT / "GATE_DECISION.json").read_text())
gate_manifest = json.loads((GATE_ROOT / "RUN_MANIFEST.json").read_text())
assert gate_manifest["status"] == "completed"
assert gate_decision["profile"] == GATE_PROFILE
if GATE_PROFILE == "full":
    assert gate_decision["status"] == "fallback_required"
    assert len(pd.read_csv(GATE_ROOT / "METRICS_PER_PATCH.csv")) == 300

display(gate_summary)
display(gate_area)
display(pd.Series({
    "status": gate_decision["status"],
    "common matched parcels": gate_decision["common_support"]["reference_parcels_all_conditions"],
    "classes with >=10 common matches": gate_decision["common_support"]["crop_classes_with_at_least_ten_matches"],
    "next path": gate_decision["next_path"],
}, name="value").to_frame())
display(Image(filename=str(GATE_ROOT / "gate_summary.png"), width=1100))
"""


DIRECT_CONCLUSION = """## Direct-gate conclusion

Each direct condition has measurable individual support, but the common set covers only
seven crop classes at the frozen minimum count, below the required eight. The direct path
therefore remains a labelled secondary domain-transfer result; it is not silently promoted
or tuned after seeing PASTIS labels.
"""


FALLBACK_MARKDOWN = """## 7. Rwanda-calibrated empirical geometry fallback

The primary geometry alternatives transfer only label-blind object-error distributions:
matched status, IoU, area ratio, normalized centroid displacement and spurious-object rate,
stratified by relative parcel area. Fidelity is tested with 32 deterministic
leave-one-Rwanda-tile-out repetitions. A shared parcel support variate keeps the three
PASTIS conditions paired. These outputs must never be described as neural inference.
"""


FALLBACK_CODE = """fallback_contract = gate["fallback_protocol"]
display(pd.Series({
    "protocol": fallback_contract["id"],
    "status": fallback_contract["status"],
    "calibration tiles": len(fallback_contract["calibration_tiles"]),
    "LOTO repetitions": fallback_contract["calibration_policy"]["deterministic_repetitions"],
    "area strata": fallback_contract["calibration_policy"]["area_strata"],
    "label policy": fallback_contract["labelling_policy"],
}, name="frozen value").to_frame())

if RERUN_FALLBACK:
    print(run_command([
        str(PYTHON),
        "src/run_direction1_empirical_fallback.py",
        "--profile", GATE_PROFILE,
    ], timeout=1800))

fallback_decision = json.loads((FALLBACK_ROOT / "FALLBACK_DECISION.json").read_text())
fidelity_decision = json.loads((FALLBACK_ROOT / "RWANDA_FIDELITY_DECISION.json").read_text())
support_decision = json.loads((FALLBACK_ROOT / "PASTIS100_SUPPORT_DECISION.json").read_text())
fallback_summary = pd.read_csv(FALLBACK_ROOT / "PASTIS100_METRICS_SUMMARY.csv")
fidelity_metrics = pd.read_csv(FALLBACK_ROOT / "RWANDA_FIDELITY_METRICS.csv")
fallback_manifest = json.loads((FALLBACK_ROOT / "RUN_MANIFEST.json").read_text())

assert fallback_decision["profile"] == GATE_PROFILE
if GATE_PROFILE == "full":
    assert fallback_decision["status"] == "fallback_authorized_for_primary_experiment"
    assert fidelity_decision["passed"] and support_decision["passed"]
    assert len(list((FALLBACK_ROOT / "predictions").rglob("*.npz"))) == 300
    assert len(fallback_manifest["artifacts"]) == 313

display(fallback_summary)
display(fidelity_metrics[[
    "source_condition", "metric", "empirical", "simulation_mean",
    "absolute_error", "threshold", "passed"
]])
display(pd.Series({
    "status": fallback_decision["status"],
    "Rwanda fidelity": fallback_decision["rwanda_fidelity_status"],
    "PASTIS100 support": fallback_decision["pastis100_support_status"],
    "common matched parcels": support_decision["common_support"]["reference_parcels"],
    "classes with >=10 common matches": support_decision["common_support"]["crop_classes_with_at_least_ten_matches"],
    "next path": fallback_decision["next_path"],
}, name="value").to_frame())
display(Image(filename=str(FALLBACK_ROOT / "figures/rwanda_loto_fidelity.png"), width=1200))
"""


FINAL = """## Validated checkpoint and next experiment

Both frozen fallback gates pass on the full profile. The empirical conditions provide
576 parcels matched by all three alternatives and ten crop classes with at least ten
common matches, so the downstream factorial crop-classification comparison is supported.

The direct neural outputs remain secondary evidence. The primary experiment must label the
three alternatives as **Rwanda-calibrated empirical geometry**, retain the oracle reference,
and preserve the official folds, 1 km/5 km blocks, grid conditions and S1/S2 views already
frozen above. The next authorized operation is the explicit full PASTIS-R download; no crop
classification effect is claimed by this notebook alone.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    notebook = nbformat.read(UNRUN, as_version=4)
    notebook.cells[0].source = INTRO
    notebook.cells[1].source = BOOTSTRAP
    notebook.cells[3].source = GUARDS
    notebook.cells[5].source = DESIGN
    notebook.cells[12].source = DIRECT_MARKDOWN
    notebook.cells[13].source = DIRECT_CODE
    notebook.cells[14].source = DIRECT_CONCLUSION
    notebook.cells = notebook.cells[:15] + [
        nbformat.v4.new_markdown_cell(FALLBACK_MARKDOWN),
        nbformat.v4.new_code_cell(FALLBACK_CODE),
        nbformat.v4.new_markdown_cell(FINAL),
    ]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    nbformat.write(notebook, UNRUN)
    if args.execute:
        executed = nbformat.from_dict(notebook)
        client = NotebookClient(
            executed,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(PROJECT_ROOT)}},
            allow_errors=False,
        )
        client.execute()
        nbformat.write(executed, RUNNED)


if __name__ == "__main__":
    main()
