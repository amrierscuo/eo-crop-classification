import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
from shapely.geometry import Point
from breizhcrops import BreizhCrops

# Load the Belle-Île dataset directly from BreizhCrops
print("Starting geospatial translation from Belle-Île to Sardinia")
belle_ile = BreizhCrops(region="belle-ile", year=2017)
belle_ile_gdf = belle_ile.geodataframe().to_crs(epsg=3857)

# Compute the centroid of Belle-Île
belle_ile_center = belle_ile_gdf.unary_union.centroid
belle_ile_x, belle_ile_y = belle_ile_center.x, belle_ile_center.y
print(f"Belle-Île centroid: {belle_ile_x}, {belle_ile_y}")

# Define the target location in Sardinia (39.385763, 9.035858) and convert to EPSG:3857
sardinia_target = gpd.GeoSeries([Point(9.035858, 39.385763)], crs="EPSG:4326").to_crs(epsg=3857)
sardinia_x, sardinia_y = sardinia_target.iloc[0].x, sardinia_target.iloc[0].y

# Compute the translation offset
dx = sardinia_x - belle_ile_x
dy = sardinia_y - belle_ile_y
print(f"Translation offset: dx={dx}, dy={dy}")

# Apply the translation to shift Belle-Île parcels to Sardinia
synthetic_sardinia_gdf = belle_ile_gdf.copy()
synthetic_sardinia_gdf["geometry"] = synthetic_sardinia_gdf.translate(dx, dy)

# Compute the new centroid for the translated dataset
synthetic_sardinia_center = synthetic_sardinia_gdf.unary_union.centroid
print(f"New synthetic Sardinia centroid: {synthetic_sardinia_center.x}, {synthetic_sardinia_center.y}")

# Compute bounding box limits of the translated dataset
xmin, ymin, xmax, ymax = synthetic_sardinia_gdf.total_bounds
print(f"Synthetic Sardinia boundaries: xmin={xmin}, ymin={ymin}, xmax={xmax}, ymax={ymax}")

# Generate a visualization with a satellite background
fig, axs = plt.subplots(1, 2, figsize=(16, 8))

# Original Belle-Île dataset
ax = axs[0]
belle_ile_gdf.plot(ax=ax, edgecolor="black", alpha=0.7)
ax.scatter(belle_ile_x, belle_ile_y, color="red", label="Belle-Île centroid", s=100)
ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)
ax.legend()
ax.set_title("Belle-Île - Original Position")

# Translated dataset over Sardinia
ax = axs[1]
synthetic_sardinia_gdf.plot(ax=ax, edgecolor="red", alpha=0.7)
ax.scatter(synthetic_sardinia_center.x, synthetic_sardinia_center.y, color="blue", label="Synthetic Sardinia centroid", s=100)
ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)
ax.legend()
ax.set_title("Synthetic Sardinia - After Geospatial Translation")

plt.tight_layout()
plt.show()

print("Geospatial translation successfully completed!")
