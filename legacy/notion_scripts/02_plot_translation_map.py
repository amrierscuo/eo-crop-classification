# 02_plot_translation_map.py
# Plots a side-by-side map comparing original Belle-Île parcels and their geometrically reprojected version in Sardinia.

import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
import os
import sys

# === FILE PATHS ===
ORIGINAL_GEOJSON_PATH = "data/belle_ile_original.geojson"
TRANSLATED_GEOJSON_PATH = "data/synthetic_sardinia.geojson"
OUTPUT_FIGURE_PATH = "figures/translation_map.png"

def plot_side_by_side(gdf_orig, gdf_trans):
    """
    Plots two GeoDataFrames side-by-side on a satellite basemap,
    showing the original and geometrically reprojected parcels.
    """
    gdf_orig = gdf_orig.to_crs(epsg=3857)
    gdf_trans = gdf_trans.to_crs(epsg=3857)

    center_orig = gdf_orig.geometry.union_all().centroid
    center_trans = gdf_trans.geometry.union_all().centroid

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    # --- Left: Original Belle-Île ---
    axs[0].set_title("Belle-Île (Original)")
    gdf_orig.plot(ax=axs[0], edgecolor="black", alpha=0.6)
    axs[0].scatter(center_orig.x, center_orig.y, color="red", s=80, label="Centroid")
    ctx.add_basemap(axs[0], source=ctx.providers.Esri.WorldImagery)
    axs[0].legend()

    # --- Right: Synthetic Sardinia (Reprojected) ---
    axs[1].set_title("Sardinia (Synthetic Reprojection)")
    gdf_trans.plot(ax=axs[1], edgecolor="red", alpha=0.6)
    axs[1].scatter(center_trans.x, center_trans.y, color="blue", s=80, label="Centroid")
    ctx.add_basemap(axs[1], source=ctx.providers.Esri.WorldImagery)
    axs[1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUTPUT_FIGURE_PATH), exist_ok=True)
    plt.savefig(OUTPUT_FIGURE_PATH, dpi=300)
    plt.show()
    print(f"✅ Figure saved to: {OUTPUT_FIGURE_PATH}")

if __name__ == "__main__":
    # Check for required files
    if not os.path.exists(ORIGINAL_GEOJSON_PATH) or not os.path.exists(TRANSLATED_GEOJSON_PATH):
        sys.exit("❌ Missing GeoJSON files. Please run 01_translate_parcels.py first.")

    print("📂 Loading GeoJSON files...")
    gdf_orig = gpd.read_file(ORIGINAL_GEOJSON_PATH)
    gdf_trans = gpd.read_file(TRANSLATED_GEOJSON_PATH)

    print("🗺️ Generating comparative map...")
    plot_side_by_side(gdf_orig, gdf_trans)
