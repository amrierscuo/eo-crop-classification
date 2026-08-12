# 07_inspect_data.py - Data & Artifact Inspector
# Author: [Your Name]
# Description:
#   - Recursively lists files in key data/model/report/figure directories.
#   - For each file, prints human-readable info (type, dimensions, preview, etc).
#   - Special routines for GeoJSON, npy, models, images, text, etc.
#   - Compares original vs synthetic npy arrays for data integrity checks.

import os
import numpy as np
import geopandas as gpd
from pathlib import Path
from tabulate import tabulate
from PIL import Image
import joblib

# Folders to summarize (edit as needed)
ROOTS = ["data", "models", "reports", "figures"]

def walk_dir(root):
    """
    Generator: walks through the directory, yields file paths.
    """
    for path, dirs, files in os.walk(root):
        for f in sorted(files):
            yield Path(path) / f

def inspect_geojson(path):
    """
    Inspects a GeoJSON: returns feature count, CRS, bounds, and columns.
    """
    try:
        gdf = gpd.read_file(path)
        crs = gdf.crs
        epsg = crs.to_epsg() if crs is not None else None
        crs_info = f"EPSG:{epsg}" if epsg else f"CRS:{crs}"
        bounds = gdf.total_bounds.round(3).tolist() if not gdf.empty else []
        bounds_str = ", ".join(map(str, bounds))
        columns = list(gdf.columns)
        return f"{len(gdf)} features, {crs_info}, bounds: [{bounds_str}], columns: {columns}"
    except Exception as e:
        return f"ERROR: {str(e)}"

def inspect_npy(path):
    """
    Inspects an npy file: shape, dtype, unique values (if 1D/2D), min/max (if >1D).
    """
    try:
        arr = np.load(path)
        info = f"shape={arr.shape}, dtype={arr.dtype}"
        if arr.ndim in (1, 2):
            unique = np.unique(arr)
            n_show = min(8, len(unique))
            unique_str = ' '.join(map(str, unique[:n_show]))
            if len(unique) > n_show:
                unique_str += " ..."
            info += f", unique: [{unique_str}]"
        if arr.ndim > 1:
            info += f", min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}"
        return info
    except Exception as e:
        return f"ERROR: {str(e)}"

def inspect_pkl(path):
    """
    Inspects a pickle/model file: type, random forest details, feature importances, etc.
    """
    try:
        model = joblib.load(path)
        info = f"type: {type(model).__name__}"
        # Scikit-learn RandomForestClassifier details
        if hasattr(model, "n_estimators"):
            info += f", n_estimators: {model.n_estimators}"
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            info += f", feat_imp: len={len(importances)} min={importances.min():.3g}, max={importances.max():.3g}"
            top = importances.argsort()[::-1][:3]
            info += f", top_idx={top.tolist()}, top_imp={[f'{importances[i]:.3g}' for i in top]}"
        if hasattr(model, "classes_"):
            info += f", classes: {model.classes_}"
        if hasattr(model, "random_state"):
            info += f", random_state: {model.random_state}"
        return info
    except Exception as e:
        return f"ERROR: {str(e)}"

def inspect_txt(path):
    """
    Reads first lines of a .txt file as preview.
    """
    try:
        with open(path, "r") as f:
            preview = ' '.join([line.strip() for line in f.readlines()[:3]])
            return f"preview: {preview[:80]}{'...' if len(preview)>80 else ''}"
    except Exception as e:
        return f"ERROR: {str(e)}"

def inspect_img(path):
    """
    Inspects an image file: format, width, height.
    """
    try:
        with Image.open(path) as img:
            info = f"{img.format}, {img.size[0]}x{img.size[1]}"
        return info
    except Exception as e:
        return f"ERROR: {str(e)}"

def inspect_file(path):
    """
    Dispatches to the right inspector based on file type.
    """
    ext = path.suffix.lower()
    if ext == ".geojson":
        return "[GeoJSON] " + inspect_geojson(path)
    if ext == ".npy":
        return "[npy] " + inspect_npy(path)
    if ext == ".pkl":
        return "[model] " + inspect_pkl(path)
    if ext == ".txt":
        return "[txt] " + inspect_txt(path)
    if ext in [".png", ".jpg", ".jpeg"]:
        return "[img] " + inspect_img(path)
    return "[file]"

def print_tree():
    """
    Prints a tree-like overview of all key project folders, with file summaries.
    """
    print("📦 DATASET STRUCTURE OVERVIEW\n")
    for root in ROOTS:
        root_path = Path(root)
        if not root_path.exists():
            continue
        print(f"┌─ {root}/")
        for p in walk_dir(root):
            indent = "│    "
            rel = p.relative_to(root)
            print(f"{indent}├─ {rel}  {inspect_file(p)}")
    print("\n")

def compare_npy(x_path, y_path, name1="A", name2="B"):
    """
    Compares two npy files: shape, min, max, difference status.
    """
    try:
        arr1, arr2 = np.load(x_path), np.load(y_path)
        diff = arr1.shape != arr2.shape or not np.allclose(arr1, arr2, equal_nan=True)
        rows = [
            [f"{name1} shape", arr1.shape],
            [f"{name2} shape", arr2.shape],
            ["Diff found", diff],
            [f"{name1} min/max", (np.nanmin(arr1), np.nanmax(arr1))],
            [f"{name2} min/max", (np.nanmin(arr2), np.nanmax(arr2))]
        ]
        print(f"\n🔎 Comparison: {x_path.name} vs {y_path.name}")
        print(tabulate(rows, tablefmt="fancy_grid"))
    except Exception as e:
        print(f"ERROR comparing {x_path} and {y_path}: {str(e)}")

def main():
    """
    Main entry point: prints file structure and key npy comparisons.
    """
    print_tree()
    # Example: compare original vs synthetic data arrays
    x_orig = Path("data/timeseries/X_original.npy")
    x_syn = Path("data/timeseries/X_synthetic.npy")
    if x_orig.exists() and x_syn.exists():
        compare_npy(x_orig, x_syn, "X_original", "X_synthetic")
    y_orig = Path("data/timeseries/y_original.npy")
    y_syn = Path("data/timeseries/y_synthetic.npy")
    if y_orig.exists() and y_syn.exists():
        compare_npy(y_orig, y_syn, "y_original", "y_synthetic")

if __name__ == "__main__":
    main()
