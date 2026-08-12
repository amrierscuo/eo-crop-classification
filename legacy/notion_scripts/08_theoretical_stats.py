# 08_theoretical_stats.py
# Compute and save theoretical statistics (mean, std for each band and class) for crop classification.
# Works on either "original" or "synthetic" datasets, depending on the parameter.

import numpy as np
import pickle
from tabulate import tabulate
import os

# === PARAMETER: Select "original" or "synthetic" ===
DATASET_MODE = "original"  # Change to "synthetic" to compute on the translated dataset

assert DATASET_MODE in ("original", "synthetic")
print(f"\n=== [MODE: {DATASET_MODE.upper()}] ===")

# === DYNAMIC PATH CONFIGURATION ===
DATA_X_PATH = f"data/timeseries/X_{DATASET_MODE}.npy"
DATA_Y_PATH = f"data/timeseries/y_{DATASET_MODE}.npy"
CLASS_LABELS_PATH = "data/timeseries/class_labels.npy"  # mapping classid -> crop name (unique, shared)
GEOJSON_PATH = "data/belle_ile_original.geojson"         # fallback for extracting class labels
THEORY_STATS_PATH = f"data/theoretical_stats_{DATASET_MODE}.pkl"
CSV_EXPORT_PATH = f"data/theoretical_stats_{DATASET_MODE}.csv"

# === BLOCK 0: Extract classid->cropname mapping from GeoJSON if not present ===
if not os.path.exists(CLASS_LABELS_PATH):
    if os.path.exists(GEOJSON_PATH):
        import geopandas as gpd
        gdf = gpd.read_file(GEOJSON_PATH)
        mapping = dict(gdf[["classid", "classname"]].drop_duplicates().values)
        np.save(CLASS_LABELS_PATH, mapping)
        print(f"[INFO] Mapping classid→cropname extracted and saved in {CLASS_LABELS_PATH}:")
        for cid, name in mapping.items():
            print(f"  {cid}: {name}")
    else:
        print(f"[WARNING] GeoJSON not found, mapping unavailable!")

# === BLOCK 1: Load Data ===
if not (os.path.exists(DATA_X_PATH) and os.path.exists(DATA_Y_PATH)):
    raise FileNotFoundError("Data not found!")

X = np.load(DATA_X_PATH)  # shape (n_samples, n_timesteps, n_bands)
y = np.load(DATA_Y_PATH)  # shape (n_samples,)

# Load class names (ID -> crop label mapping)
if os.path.exists(CLASS_LABELS_PATH):
    class_labels = np.load(CLASS_LABELS_PATH, allow_pickle=True).item()
else:
    class_labels = {int(cid): f"Class_{cid}" for cid in np.unique(y)}

print(f"\n[INFO] X shape: {X.shape}, y shape: {y.shape}, unique classes: {np.unique(y)}")

# === BLOCK 2: Compute theoretical statistics per class ===
theory_stats = {}
for class_id in np.unique(y):
    mask = (y == class_id)
    Xc = X[mask]  # shape: (n_samples_in_class, n_timesteps, n_bands)
    mean = np.nanmean(Xc, axis=(0, 1))
    std = np.nanstd(Xc, axis=(0, 1))
    theory_stats[int(class_id)] = {
        "mean": mean,
        "std": std,
        "count": Xc.shape[0],
        "label": class_labels.get(int(class_id), f"Class_{class_id}")
    }

# === BLOCK 3: Display results in a table ===
rows = []
for cid, stats in theory_stats.items():
    rows.append([
        cid,
        stats["label"],
        stats["count"],
        np.round(stats["mean"], 2).tolist(),
        np.round(stats["std"], 2).tolist()
    ])
print("\n[THEORETICAL STATISTICS TABLE]")
print(tabulate(
    rows,
    headers=["Class", "Label", "Count", "Mean (per band)", "Std (per band)"],
    tablefmt="fancy_grid", numalign="center")
)

# === BLOCK 4: Save theoretical stats to file ===
with open(THEORY_STATS_PATH, "wb") as f:
    pickle.dump(theory_stats, f)
print(f"\n[INFO] Theoretical statistics saved to {THEORY_STATS_PATH}")

# (Optional) CSV export for external use
try:
    import pandas as pd
    df = pd.DataFrame([
        {
            "Class": cid,
            "Label": stats["label"],
            "Count": stats["count"],
            **{f"Mean_band_{i}": v for i, v in enumerate(stats["mean"])},
            **{f"Std_band_{i}": v for i, v in enumerate(stats["std"])}
        }
        for cid, stats in theory_stats.items()
    ])
    df.to_csv(CSV_EXPORT_PATH, index=False)
    print(f"[INFO] Theoretical statistics exported to {CSV_EXPORT_PATH}")
except ImportError:
    print("[INFO] pandas not installed, CSV export skipped.")

# === BLOCK 5: Reload and check theoretical statistics ===
with open(THEORY_STATS_PATH, "rb") as f:
    loaded_stats = pickle.load(f)

print("\n[CHECK: RELOADED THEORETICAL STATS]")
for cid in loaded_stats:
    print(f"Class {cid} ({loaded_stats[cid]['label']}): mean per band: {np.round(loaded_stats[cid]['mean'], 2)}")

# === BLOCK 6: Compare one class (e.g., class 7) ===
target_class = 7
if target_class in theory_stats:
    idx = (y == target_class)
    Xc = X[idx]
    real_mean = np.nanmean(Xc, axis=(0, 1))
    theory_mean = loaded_stats[target_class]['mean']
    diff = real_mean - theory_mean
    print(f"\n[Comparison for class {target_class} ({loaded_stats[target_class]['label']})]")
    print("Theoretical mean:", np.round(theory_mean, 3))
    print("Actual mean    :", np.round(real_mean, 3))
    print("Difference     :", np.round(diff, 3))
