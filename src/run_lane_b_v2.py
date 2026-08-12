"""Run four Lane B conditions on the cloud-masked 2017 time series."""

from __future__ import annotations

import faulthandler
import importlib.util
import json
from pathlib import Path

import numpy as np


faulthandler.enable()

PROJECT = Path(__file__).resolve().parents[1]
V1_DATA = PROJECT / "data" / "lane_b_pilot"
V2_DATA = PROJECT / "data" / "lane_b_v2"
RASTER_DIR = V2_DATA / "source" / "sentinel2_l2a_masked"
SOURCE_MANIFEST = RASTER_DIR / "SOURCE_MANIFEST.json"
RESULTS = PROJECT / "outputs" / "lane_b_v2"
PARCELS = V1_DATA / "prepared" / "belle_ile_2017_l2a_parcels.gpkg"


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


def availability(features: np.ndarray, dates: list[str]) -> dict:
    finite = np.isfinite(features)
    parcel_date_finite = finite.all(axis=2)
    return {
        "finite_value_fraction": float(finite.mean()),
        "complete_parcel_count": int(finite.all(axis=(1, 2)).sum()),
        "observed_parcel_date_count": int(parcel_date_finite.sum()),
        "parcel_date_count": int(parcel_date_finite.size),
        "per_date_observed_parcels": {
            date: int(parcel_date_finite[:, index].sum())
            for index, date in enumerate(dates)
        },
    }


def main() -> None:
    recompute_module = load_module(
        "recompute_raster_features", PROJECT / "src" / "recompute_raster_features.py"
    )
    compare_module = load_module(
        "compare_lane_b_features", PROJECT / "src" / "compare_lane_b_features.py"
    )
    source_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    dates = [item["date"] for item in source_manifest["items"]]
    rasters = [RASTER_DIR / item["raster"] for item in source_manifest["items"]]
    missing = [str(path) for path in rasters if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source rasters: {missing}")

    conditions = [
        ("utm30_nearest", "EPSG:32630", "nearest"),
        ("utm30_bilinear", "EPSG:32630", "bilinear"),
        ("lambert93_nearest", "EPSG:2154", "nearest"),
        ("lambert93_bilinear", "EPSG:2154", "bilinear"),
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_reports = {}
    feature_paths = {}
    feature_arrays = {}
    ids_by_condition = {}
    for name, target_crs, kernel in conditions:
        output = RESULTS / f"features_{name}.npz"
        print(f"RUN {name}", flush=True)
        report = recompute_module.recompute(
            rasters,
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
        ids, features = read_features(output)
        report["availability"] = availability(features, dates)
        run_reports[name] = report
        feature_paths[name] = output
        feature_arrays[name] = features
        ids_by_condition[name] = ids

    reference_name = "utm30_nearest"
    comparisons = [
        ("native_kernel_control", reference_name, "utm30_bilinear"),
        ("crs_effect_nearest", reference_name, "lambert93_nearest"),
        ("crs_plus_kernel_effect", reference_name, "lambert93_bilinear"),
        ("kernel_effect_lambert93", "lambert93_nearest", "lambert93_bilinear"),
    ]
    comparison_reports = {}
    for name, reference_condition, alternative_condition in comparisons:
        reference = feature_arrays[reference_condition]
        alternative = feature_arrays[alternative_condition]
        if not np.array_equal(
            ids_by_condition[reference_condition], ids_by_condition[alternative_condition]
        ):
            raise RuntimeError(f"Parcel ID mismatch in comparison {name}")
        report = compare_module.summarize(reference, alternative)
        reference_finite = np.isfinite(reference)
        alternative_finite = np.isfinite(alternative)
        report.update(
            {
                "reference_condition": reference_condition,
                "alternative_condition": alternative_condition,
                "effect_definition": "alternative minus reference",
                "digital_number_scale_to_reflectance": 0.0001,
                "mean_absolute_difference_reflectance": (
                    report["mean_absolute_difference"] * 0.0001
                ),
                "rmse_reflectance": report["root_mean_square_difference"] * 0.0001,
                "finite_fraction_reference": float(reference_finite.mean()),
                "finite_fraction_alternative": float(alternative_finite.mean()),
                "finite_only_reference_values": int(
                    (reference_finite & ~alternative_finite).sum()
                ),
                "finite_only_alternative_values": int(
                    (~reference_finite & alternative_finite).sum()
                ),
            }
        )
        comparison_reports[name] = report
        (RESULTS / f"comparison_{name}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    native_control_exact = bool(
        np.array_equal(
            ids_by_condition[reference_name], ids_by_condition["utm30_bilinear"]
        )
        and np.array_equal(
            feature_arrays[reference_name],
            feature_arrays["utm30_bilinear"],
            equal_nan=True,
        )
    )
    master = {
        "status": "completed",
        "version": "lane_b_v2_cloud_masked_timeseries",
        "scope": "expanded controlled Lane B experiment; not the historical benchmark",
        "source_manifest": str(SOURCE_MANIFEST.resolve()),
        "parcel_count": int(feature_arrays[reference_name].shape[0]),
        "time_steps": int(feature_arrays[reference_name].shape[1]),
        "band_count": int(feature_arrays[reference_name].shape[2]),
        "band_order": source_manifest["output_bands"],
        "dates": dates,
        "reflectance_scale": 0.0001,
        "native_grid_control_exact": native_control_exact,
        "conditions": run_reports,
        "comparisons": comparison_reports,
    }
    master_path = RESULTS / "LANE_B_V2_FEATURE_REPORT.json"
    master_path.write_text(
        json.dumps(master, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": master["status"],
                "shape": list(feature_arrays[reference_name].shape),
                "native_grid_control_exact": native_control_exact,
                "availability": {
                    name: report["availability"] for name, report in run_reports.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
