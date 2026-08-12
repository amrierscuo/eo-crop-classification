# 03_prepare_datasets.py - Complete pipeline for generating and diagnosing original and synthetic time series datasets for crop classification experiments.
# Author: [Your Name]
# Date: [Date]
# Description:
#   - Loads the original BreizhCrops parcel dataset (Belle-Île, 2017).
#   - Loads the synthetic (translated) Sardinia dataset as GeoJSON.
#   - Normalizes, pads, and aligns the time series data for ML models.
#   - Calculates and prints geometric diagnostics to ensure the reprojection is precise.
#   - Outputs ready-to-use NumPy arrays for both original and synthetic datasets.

import os
import logging
import numpy as np
import geopandas as gpd
from breizhcrops import BreizhCrops
from shapely.geometry import Polygon
from shapely.affinity import translate as shp_translate
from shapely.validation import make_valid
from pathlib import Path
from tabulate import tabulate
import warnings

# ----------------- CONFIGURATION -----------------
YEAR = 2017
REGION = "belle-ile"
LEVEL = "L1C"
OUTPUT_DIR = "data/timeseries/"
SYNTHETIC_PATH = "data/synthetic_sardinia.geojson"
PAD_VALUE = -1.0
METRIC_NAMES = ["Hausdorff (m)", "Δ Centroid (m)", "Δ Area (%)"]
# -------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
log = logging.getLogger(__name__)

def normalize_pad(X_list, pad_val=PAD_VALUE):
    """
    Normalize all time series (per sample) to zero mean/unit std (per band).
    Pads each sample to the max sequence length found, using pad_val for missing timesteps.
    Returns: array of shape (n_samples, maxlen, n_bands)
    """
    norm = [(x - np.nanmean(x, axis=0)) / (np.nanstd(x, axis=0) + 1e-6) for x in X_list]
    maxlen = max(x.shape[0] for x in norm)
    bands = norm[0].shape[1] if len(norm) > 0 else 0
    padded = np.full((len(norm), maxlen, bands), pad_val, np.float32)
    for i, seq in enumerate(norm):
        if seq.size > 0:
            padded[i, :seq.shape[0]] = np.nan_to_num(seq, nan=pad_val)
    return padded

def print_geometric_report(dx, dy, metrics, gdf_orig, gdf_syn):
    """
    Print a table summarizing geometric alignment between original and synthetic (translated) datasets.
    """
    print("\n📄 GEOMETRIC DIAGNOSTIC REPORT")
    print("="*50)
    table_data = [
        ["Metric", "Value"],
        ["Number of parcels (original)", len(gdf_orig)],
        ["Number of parcels (synthetic)", len(gdf_syn)],
        ["Original CRS", str(gdf_orig.crs)],
        ["Synthetic CRS", str(gdf_syn.crs)],
        ["Translation ΔX (m)", f"{dx:.2f}"],
        ["Translation ΔY (m)", f"{dy:.2f}"],
        ["Mean Hausdorff (m)", f"{np.mean(metrics['Hausdorff (m)']):.4f} ± {np.std(metrics['Hausdorff (m)']):.4f}"],
        ["Max area variation (%)", f"{np.max(metrics['Δ Area (%)']):.4f}"]
    ]
    print(tabulate(table_data[1:], headers=table_data[0], tablefmt="fancy_grid"))

def calculate_geometric_metrics(gdf_orig, gdf_syn, dx, dy):
    """
    For each parcel: checks how closely the synthetic geometry matches a rigid translation of the original.
    Returns metrics for Hausdorff distance, centroid delta, and area variation.
    """
    metrics = {name: [] for name in METRIC_NAMES}
    for orig_geom, syn_geom in zip(gdf_orig.geometry, gdf_syn.geometry):
        orig_geom = make_valid(orig_geom)
        syn_geom = make_valid(syn_geom)
        # Apply the theoretical translation to the original geometry
        translated = shp_translate(orig_geom, xoff=dx, yoff=dy)
        # Hausdorff distance between expected and actual synthetic geometry
        hd = translated.hausdorff_distance(syn_geom)
        metrics["Hausdorff (m)"].append(hd)
        # Centroid shift (should be zero in perfect rigid translation)
        c_orig = orig_geom.centroid
        c_syn = syn_geom.centroid
        delta = np.linalg.norm([c_syn.x - c_orig.x - dx, c_syn.y - c_orig.y - dy])
        metrics["Δ Centroid (m)"].append(delta)
        # Area change as a percentage
        area_diff = abs(orig_geom.area - syn_geom.area) / orig_geom.area * 100
        metrics["Δ Area (%)"].append(area_diff)
    return metrics

def print_dataset_stats(X_norm, y, gdf):
    """
    Print main statistics about the processed dataset:
    - Number of samples, unique classes, sequence lengths, area, bands.
    - Class distribution.
    - Band-level mean, std, min, max.
    - Spatial info: area min/max, median, density.
    """
    seq_lengths = [np.count_nonzero(seq[:,0] != PAD_VALUE) for seq in X_norm]
    areas = gdf.geometry.area
    unique, counts = np.unique(y, return_counts=True)
    print("\n📊 DATASET SUMMARY STATISTICS")
    print("="*40)
    print(tabulate([
        ["Number of parcels", len(X_norm)],
        ["Unique classes", len(unique)],
        ["Avg. sequence length", f"{np.mean(seq_lengths):.1f} ± {np.std(seq_lengths):.1f}"],
        ["Mean parcel area", f"{areas.mean():.1f} ± {areas.std():.1f} m²"],
        ["Bands per sample", X_norm.shape[2]]
    ], headers=["Metric", "Value"], tablefmt="fancy_grid"))
    print("\n📈 CLASS DISTRIBUTION")
    print(tabulate(sorted(zip(unique, counts), key=lambda x: -x[1]), headers=["Class", "Samples"], tablefmt="github"))
    print("\n🌾 BAND STATISTICS (normalized data)")
    band_stats = []
    for b in range(X_norm.shape[2]):
        band_data = X_norm[..., b]
        mask = band_data != PAD_VALUE
        band_stats.append((f"Band {b}", f"{np.mean(band_data[mask]):.2f}", f"{np.std(band_data[mask]):.2f}", f"{np.min(band_data[mask]):.2f}", f"{np.max(band_data[mask]):.2f}"))
    print(tabulate(band_stats, headers=["Band", "Mean", "Std", "Min", "Max"], tablefmt="presto"))
    print("\n🗺️ SPATIAL STATISTICS")
    print(tabulate([
        ["Min area", f"{areas.min():.1f} m²"],
        ["Max area", f"{areas.max():.1f} m²"],
        ["Median area", f"{np.median(areas):.1f} m²"],
        ["Parcel density", f"{len(gdf) / gdf.geometry.union_all().convex_hull.area * 1e6:.1f} parcels/km²"]
    ], tablefmt="psql"))

def prepare_all():
    """
    Main pipeline to generate processed datasets for experiments:
    1. Loads the original Belle-Île and the synthetic Sardinia GeoJSONs.
    2. Aligns CRS, computes translation parameters.
    3. Runs diagnostics to confirm perfect reprojection.
    4. Normalizes and pads time series.
    5. Saves all arrays (X/y for original and synthetic) for ML training.
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    try:
        log.info("Loading BreizhCrops original dataset (Belle-Île)...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            bc = BreizhCrops(region=REGION, year=YEAR, preload_ram=True)
            gdf_orig = bc.geodataframe()
        # Make sure the geometry column is properly set (no FutureWarning!)
        gdf_orig = gdf_orig.set_geometry("geometry")

        log.info("Loading synthetic (translated) Sardinia dataset...")
        gdf_syn = gpd.read_file(SYNTHETIC_PATH)
        gdf_syn = gdf_syn.set_geometry("geometry")

        # Align both datasets to the same projected CRS (Web Mercator)
        gdf_orig = gdf_orig.to_crs(3857)
        gdf_syn = gdf_syn.to_crs(3857)

        # Compute translation offset by centroid difference
        c_orig = gdf_orig.geometry.union_all().centroid
        c_syn = gdf_syn.geometry.union_all().centroid
        dx, dy = c_syn.x - c_orig.x, c_syn.y - c_orig.y

        log.info(f"Translation parameters: ΔX={dx:.2f}m, ΔY={dy:.2f}m")
        log.info("Calculating geometric diagnostics...")
        metrics = calculate_geometric_metrics(gdf_orig, gdf_syn, dx, dy)
        print_geometric_report(dx, dy, metrics, gdf_orig, gdf_syn)

        log.info("Normalizing and padding time series data...")
        X_norm = normalize_pad(bc.X_list)
        y = gdf_orig["classid"].values
        print_dataset_stats(X_norm, y, gdf_orig)

        log.info("Saving dataset arrays to disk...")
        np.save(Path(OUTPUT_DIR, "X_original.npy"), X_norm)
        np.save(Path(OUTPUT_DIR, "y_original.npy"), y)
        np.save(Path(OUTPUT_DIR, "X_synthetic.npy"), X_norm)
        np.save(Path(OUTPUT_DIR, "y_synthetic.npy"), y)

        log.info("✅ Dataset preparation pipeline completed successfully!")
    except Exception as e:
        log.error(f"❌ Critical error: {str(e)}")
        raise

if __name__ == "__main__":
    prepare_all()
