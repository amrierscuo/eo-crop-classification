"""Run and compare four reproducible Lane B conditions."""

from __future__ import annotations

import importlib.util
import json
import faulthandler
from pathlib import Path

import numpy as np

faulthandler.enable()


PROJECT = Path(__file__).resolve().parents[1]
PILOT_DATA = PROJECT / "data" / "lane_b_pilot"
RESULTS = PROJECT / "outputs" / "lane_b_pilot"
PARCELS = PILOT_DATA / "prepared" / "belle_ile_2017_l2a_parcels.gpkg"
RASTERS = sorted((PILOT_DATA / "source" / "sentinel2_l2a").glob("*.tif"))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return archive["ids"], archive["features"]


def main() -> None:
    recompute_module = load_module(
        "recompute_raster_features", PROJECT / "src" / "recompute_raster_features.py"
    )
    compare_module = load_module(
        "compare_lane_b_features", PROJECT / "src" / "compare_lane_b_features.py"
    )
    if len(RASTERS) != 3:
        raise RuntimeError(f"Expected three local rasters, found {len(RASTERS)}")

    conditions = [
        ("utm30_nearest", "EPSG:32630", "nearest"),
        ("utm30_bilinear", "EPSG:32630", "bilinear"),
        ("lambert93_nearest", "EPSG:2154", "nearest"),
        ("lambert93_bilinear", "EPSG:2154", "bilinear"),
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_reports = {}
    feature_paths = {}
    for name, target_crs, kernel in conditions:
        output = RESULTS / f"features_{name}.npz"
        print(f"RUN {name}", flush=True)
        report = recompute_module.recompute(
            RASTERS,
            PARCELS,
            output,
            id_column="parcel_id",
            target_crs=target_crs,
            resolution=10.0,
            origin_x=0.0,
            origin_y=0.0,
            resampling=kernel,
            all_touched=False,
        )
        run_reports[name] = report
        feature_paths[name] = output

    comparisons = [
        ("native_kernel_control", "utm30_nearest", "utm30_bilinear"),
        ("crs_effect_nearest", "utm30_nearest", "lambert93_nearest"),
        ("crs_plus_kernel_effect", "utm30_nearest", "lambert93_bilinear"),
        ("kernel_effect_lambert93", "lambert93_nearest", "lambert93_bilinear"),
    ]
    comparison_reports = {}
    for name, reference_name, alternative_name in comparisons:
        reference_ids, reference = read_features(feature_paths[reference_name])
        alternative_ids, alternative = read_features(feature_paths[alternative_name])
        if not np.array_equal(reference_ids, alternative_ids):
            raise RuntimeError(f"Parcel ID mismatch in comparison {name}")
        report = compare_module.summarize(reference, alternative)
        report.update(
            {
                "reference_condition": reference_name,
                "alternative_condition": alternative_name,
                "effect_definition": "alternative minus reference",
                "digital_number_scale_to_reflectance": 0.0001,
                "mean_absolute_difference_reflectance": (
                    report["mean_absolute_difference"] * 0.0001
                ),
                "rmse_reflectance": report["root_mean_square_difference"] * 0.0001,
                "finite_fraction_reference": float(np.isfinite(reference).mean()),
                "finite_fraction_alternative": float(np.isfinite(alternative).mean()),
            }
        )
        comparison_reports[name] = report
        (RESULTS / f"comparison_{name}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    reference_ids, reference = read_features(feature_paths["utm30_nearest"])
    native_bilinear_ids, native_bilinear = read_features(
        feature_paths["utm30_bilinear"]
    )
    native_control_exact = bool(
        np.array_equal(reference_ids, native_bilinear_ids)
        and np.array_equal(reference, native_bilinear, equal_nan=True)
    )
    master = {
        "status": "completed",
        "scope": "controlled Lane B pilot, not a reproduction of historical benchmark tables",
        "parcel_count": int(reference.shape[0]),
        "time_steps": int(reference.shape[1]),
        "band_count": int(reference.shape[2]),
        "band_order": ["B02", "B03", "B04", "B08"],
        "dates": [path.name[:10] for path in RASTERS],
        "reflectance_scale": 0.0001,
        "native_grid_control_exact": native_control_exact,
        "conditions": run_reports,
        "comparisons": comparison_reports,
    }
    master_path = RESULTS / "LANE_B_PILOT_REPORT.json"
    master_path.write_text(
        json.dumps(master, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(master, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
