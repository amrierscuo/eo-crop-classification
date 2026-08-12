# 09_geometric_reprojection_experiments.py
"""
Performs synthetic domain shift experiments using various geometric reprojection strategies.
For each scenario, it generates shifted geometries, trains/tests a classifier, and saves metrics.
"""

import numpy as np
import geopandas as gpd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from shapely.affinity import translate

# === CONFIGURATION ===
GEOJSON_PATH = "data/belle_ile_original.geojson"
X_PATH = "data/timeseries/X_original.npy"
y_PATH = "data/timeseries/y_original.npy"
RESULTS_PATH = "reports/geometric_reprojection_results.csv"

SCENARIOS = [
    {
        "name": "baseline_geometric_reprojection",
        "description": "Rigid translation of all geometries by a fixed offset (ideal, topology preserved).",
        "function": "apply_baseline_reprojection",
        "params": {"dx": 1360016.67, "dy": -1218787.70}
    },
    {
        "name": "random_local_translation",
        "description": "Each geometry shifted by random local offset (simulates registration noise).",
        "function": "apply_random_local_translation",
        "params": {"max_offset": 500}  # meters
    },
    {
        "name": "affine_transformation",
        "description": "Affine transformation (translation + rotation + scale).",
        "function": "apply_affine_transformation",
        "params": {"dx": 1360016.67, "dy": -1218787.70, "angle_deg": 10, "scale": 1.05}
    }
    # ...you can add more scenarios as needed
]

# === REPROJECTION FUNCTIONS ===

def apply_baseline_reprojection(gdf, dx, dy):
    """
    Rigidly translate all geometries by a fixed offset (dx, dy).
    """
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.translate(dx, dy)
    return gdf

def apply_random_local_translation(gdf, max_offset=100.0):
    """
    Apply a random local translation to each geometry.
    max_offset: maximum offset in meters (in CRS units, typically meters in EPSG:3857)
    """
    def _random_shift(geom):
        dx = np.random.uniform(-max_offset, max_offset)
        dy = np.random.uniform(-max_offset, max_offset)
        return translate(geom, dx, dy)
    gdf = gdf.copy()
    gdf['geometry'] = gdf['geometry'].apply(_random_shift)
    return gdf

def apply_affine_transformation(gdf, dx, dy, angle_deg, scale):
    """
    Apply a general affine transformation: translate, then scale, then rotate each geometry.
    """
    from shapely import affinity
    gdf = gdf.copy()
    angle_rad = np.deg2rad(angle_deg)
    gdf["geometry"] = [
        affinity.rotate(
            affinity.scale(
                affinity.translate(geom, dx, dy),
                xfact=scale, yfact=scale, origin="centroid"
            ),
            angle_deg, origin="centroid"
        )
        for geom in gdf.geometry
    ]
    return gdf

# === MAIN EXPERIMENT FUNCTION ===

def run_experiment(scenario):
    """
    Runs one geometric domain shift scenario:
    - Applies the selected geometric transformation to the dataset.
    - Trains and tests a classifier.
    - Prints classification metrics and returns summary results.
    """
    print(f"\n▶️ [SCENARIO] {scenario['name']}: {scenario['description']}")
    gdf = gpd.read_file(GEOJSON_PATH)
    reproj_func = globals()[scenario["function"]]
    gdf_shifted = reproj_func(gdf, **scenario["params"])
    X = np.load(X_PATH)
    y = np.load(y_PATH)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X.reshape(X.shape[0], -1), y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Classification report and confusion matrix (with zero_division fix)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, y_pred)

    # Print compact summary table
    df_report = pd.DataFrame(report).T
    print("\n📊 CLASSIFICATION REPORT (macro avg shown below):")
    print(df_report.round(3).loc[["accuracy", "macro avg", "weighted avg"]])
    print("\nClass-wise precision/recall/f1:")
    print(df_report.round(3).drop(["accuracy", "macro avg", "weighted avg"], errors='ignore'))

    print("\nConfusion matrix (rows=true, cols=pred):\n", matrix)

    # Diagnostic warning if the baseline scenario is not perfect
    if scenario['name'] == "baseline_geometric_reprojection" and report["accuracy"] < 0.99:
        print("\n⚠️ [DIAGNOSTIC] Accuracy < 100% in ideal geometry translation.")
        print("Possible causes: overfitting, split leakage, shuffle, class imbalance, different preprocessing between train/test.")
        print("Check if temporal data perfectly matches between source and target.")

    return {
        "scenario": scenario["name"],
        "description": scenario["description"],
        "accuracy": round(report["accuracy"], 3),
        "macro_f1": round(report["macro avg"]["f1-score"], 3),
        "macro_precision": round(report["macro avg"]["precision"], 3),
        "macro_recall": round(report["macro avg"]["recall"], 3),
    }

# === EXPERIMENTAL MAIN LOOP ===

if __name__ == "__main__":
    results = []
    for scenario in SCENARIOS:
        res = run_experiment(scenario)
        results.append(res)
    df_results = pd.DataFrame(results)
    df_results.to_csv(RESULTS_PATH, index=False)
    print(f"\n✅ All scenarios completed. Results saved in {RESULTS_PATH}")
