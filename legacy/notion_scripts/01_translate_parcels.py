# 01_translate_parcels.py
# Performs a rigid geometric reprojection of all Belle-Île parcels into Sardinia, preserving topology.
# Useful for synthetic domain shift experiments in crop classification.

import warnings
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
from shapely.geometry import Point
from breizhcrops import BreizhCrops
import os

# === 1. Load the original Belle-Île dataset ===
print("▶️ Loading Belle-Île parcels from BreizhCrops...")

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    belle_ile = BreizhCrops(region="belle-ile", year=2017)
    belle_ile_gdf = belle_ile.geodataframe().to_crs(epsg=3857)  # Project to Web Mercator (meters)

# === 2. Compute centroid of Belle-Île area (for reprojection) ===
belle_ile_centroid = belle_ile_gdf.geometry.union_all().centroid
belle_ile_x, belle_ile_y = belle_ile_centroid.x, belle_ile_centroid.y
print(f"📍 Belle-Île centroid: x={belle_ile_x:.2f}, y={belle_ile_y:.2f}")

# === 3. Define target coordinates in Sardinia (where to project the dataset) ===
# Example: near Quartu Sant'Elena / Cagliari
sardinia_target = gpd.GeoSeries([Point(9.035858, 39.385763)], crs="EPSG:4326").to_crs(epsg=3857)
sardinia_x, sardinia_y = sardinia_target.iloc[0].x, sardinia_target.iloc[0].y

# === 4. Compute translation offset (dx, dy) to align Belle-Île centroid to target in Sardinia ===
dx = sardinia_x - belle_ile_x
dy = sardinia_y - belle_ile_y
print(f"🔀 Translation offset: dx={dx:.2f}, dy={dy:.2f}")

# === 5. Apply rigid translation to all Belle-Île geometries ===
# This produces a synthetic "Sardinia" dataset with identical topology to Belle-Île
synthetic_sardinia_gdf = belle_ile_gdf.copy()
synthetic_sardinia_gdf["geometry"] = synthetic_sardinia_gdf.translate(dx, dy)
synthetic_sardinia_gdf = synthetic_sardinia_gdf.set_geometry("geometry")

# === 6. Save results to GeoJSON for downstream analysis ===
os.makedirs("data", exist_ok=True)
belle_ile_gdf.to_file("data/belle_ile_original.geojson", driver="GeoJSON")
synthetic_sardinia_gdf.to_file("data/synthetic_sardinia.geojson", driver="GeoJSON")
print("💾 Files saved in 'data/' directory.")

# === 7. Debug: Print new centroid after reprojection ===
print("✅ Geometric translation completed.")
print(f"📍 Synthetic dataset new centroid: {synthetic_sardinia_gdf.geometry.union_all().centroid}")

# === 8. (Optional) Visualization: Original and Synthetic on satellite basemap ===
VISUALIZE = True
if VISUALIZE:
    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    belle_ile_gdf.plot(ax=axs[0], edgecolor="black", alpha=0.6)
    axs[0].scatter(belle_ile_x, belle_ile_y, color="red", s=80, label="Centroid")
    ctx.add_basemap(axs[0], source=ctx.providers.Esri.WorldImagery)
    axs[0].set_title("Belle-Île - Original")
    axs[0].legend()

    synthetic_sardinia_gdf.plot(ax=axs[1], edgecolor="red", alpha=0.6)
    axs[1].scatter(sardinia_x, sardinia_y, color="blue", s=80, label="Centroid")
    ctx.add_basemap(axs[1], source=ctx.providers.Esri.WorldImagery)
    axs[1].set_title("Sardinia - Synthetic (Geometric Reprojection)")
    axs[1].legend()

    plt.tight_layout()
    plt.show()
