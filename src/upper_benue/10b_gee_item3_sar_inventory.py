"""
10b_gee_item3_sar_inventory.py
==============================
Item 3: Export 30 m aggregated Sentinel-1 SAR flood inventory raster in EPSG:32632
(results/flood_inventory_30m.tif), compute total inundated area & domain share
(results/flood_inventory_area.txt), and render results/fig_flood_inventory.png at 300 DPI.
"""

from pathlib import Path
import ee
import geemap
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.merge import merge as rio_merge
import requests
from shapely.geometry import Point, box as shapely_box

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

ee.Initialize(project="ee-geodev")
print("EE initialized.", flush=True)

# Load AOI in native EPSG:32632 for local raster/cartography, and EPSG:4326 for GEE bounds
gdf_aoi_utm = gpd.read_file(DATA_DIR / "Study_Area.geojson")
if gdf_aoi_utm.crs is None:
    gdf_aoi_utm = gdf_aoi_utm.set_crs("EPSG:32632")
elif str(gdf_aoi_utm.crs) != "EPSG:32632":
    gdf_aoi_utm = gdf_aoi_utm.to_crs("EPSG:32632")

gdf_aoi_4326 = gdf_aoi_utm.to_crs("EPSG:4326")
ee_obj = geemap.gdf_to_ee(gdf_aoi_4326)
aoi_4326 = (ee_obj if isinstance(ee_obj, ee.Geometry) else ee_obj.geometry()).simplify(500)

FLOOD_WINDOWS = [
    {"year": 2018, "pre": ("2018-06-01", "2018-07-15"), "post": ("2018-08-01", "2018-08-31")},
    {"year": 2019, "pre": ("2019-06-01", "2019-07-15"), "post": ("2019-09-01", "2019-09-30")},
    {"year": 2020, "pre": ("2020-06-01", "2020-07-15"), "post": ("2020-09-01", "2020-09-30")},
    {"year": 2022, "pre": ("2022-06-01", "2022-07-15"), "post": ("2022-09-01", "2022-09-30")},
    {"year": 2024, "pre": ("2024-06-01", "2024-07-15"), "post": ("2024-09-01", "2024-09-30")},
]

jrc_gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
permanent_water = jrc_gsw.gt(80)

def build_flood_image(region_geom):
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region_geom)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select("VV")
    )
    event_masks = []
    for win in FLOOD_WINDOWS:
        pre_img = s1_col.filterDate(win["pre"][0], win["pre"][1]).median()
        post_img = s1_col.filterDate(win["post"][0], win["post"][1]).median()
        db_drop = pre_img.subtract(post_img)
        flooded = db_drop.gt(2.0).And(post_img.lt(-14.0)).unmask(0)
        event_masks.append(flooded)
    return (
        ee.ImageCollection(event_masks)
        .max()
        .where(permanent_water, 0)
        .unmask(0)
        .toUint8()
    )

# Download 30 m binary inventory in EPSG:32632 via 6x6 tiles (filtering S1 per tile to stay under memory cap)
inv_30m_path = RESULTS_DIR / "flood_inventory_30m.tif"
if not inv_30m_path.exists():
    print("Downloading 30 m binary flood inventory (EPSG:32632) in 6x6 tiles...", flush=True)
    aoi_union = gdf_aoi_4326.geometry.union_all()
    minx, miny, maxx, maxy = gdf_aoi_4326.total_bounds
    xs = np.linspace(minx, maxx, 7)
    ys = np.linspace(miny, maxy, 7)
    tile_files = []
    idx = 0
    for i in range(6):
        for j in range(6):
            idx += 1
            poly = shapely_box(float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1]))
            if not aoi_union.intersects(poly):
                continue
            tbox = ee.Geometry.Rectangle([float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1])])
            tf = RESULTS_DIR / f"_tmp_inv_utm_{idx}.tif"
            cum_tile = build_flood_image(tbox)
            url = cum_tile.getDownloadURL({
                "scale": 30,
                "region": tbox,
                "format": "GEO_TIFF",
                "crs": "EPSG:32632",
            })
            resp = requests.get(url, timeout=180)
            if resp.status_code != 200:
                print(f"  Tile {idx} error {resp.status_code}: {resp.text[:200]}", flush=True)
            resp.raise_for_status()
            tf.write_bytes(resp.content)
            print(f"  Tile {idx}/36: {len(resp.content):,} bytes", flush=True)
            tile_files.append(tf)

    srcs = [rasterio.open(tf) for tf in tile_files]
    mosaic, out_trans = rio_merge(srcs)
    out_meta = srcs[0].meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_trans,
        "compress": "lzw",
    })
    with rasterio.open(inv_30m_path, "w", **out_meta) as dest:
        dest.write(mosaic)
    for s in srcs:
        s.close()
    for tf in tile_files:
        tf.unlink(missing_ok=True)
    print(f"Saved 30 m flood inventory (EPSG:32632) -> {inv_30m_path}", flush=True)

# Compute exact area from the 30 m EPSG:32632 raster clipped to Study_Area.geojson
with rasterio.open(inv_30m_path) as src:
    arr, _ = rio_mask(src, [g.__geo_interface__ for g in gdf_aoi_utm.geometry], crop=True, nodata=255)
    inv = arr[0]
    b = src.bounds
    extent = [b.left, b.right, b.bottom, b.top]

PX_KM2 = 0.0009  # exact 30 m x 30 m UTM pixel in EPSG:32632
flood_px = int((inv == 1).sum())
area_km2 = flood_px * PX_KM2
share_pct = 100.0 * area_km2 / 96771.54

note = (
    f"SAR flood inventory area (2018-2024, 30 m EPSG:32632): {area_km2:,.1f} km² "
    f"({share_pct:.2f}% of the 96,771.54 km² Upper Benue Basin domain; "
    f"{flood_px:,} flooded pixels).\n"
)
(RESULTS_DIR / "flood_inventory_area.txt").write_text(note, encoding="utf-8")
print("\n" + note, flush=True)

# Plot fig_flood_inventory.png (300 DPI) in EPSG:32632
print("Rendering fig_flood_inventory.png (300 DPI)...", flush=True)
step = 5
inv_ds = inv[::step, ::step]

fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
fig.patch.set_facecolor("white")

gdf_aoi_utm.plot(ax=ax, facecolor="#F5F5F0", edgecolor="#444444", linewidth=1.0, zorder=1)

flood_rgba = np.zeros((*inv_ds.shape, 4), dtype=np.float32)
flood_rgba[inv_ds == 1] = [0.05, 0.35, 0.78, 0.85]
ax.imshow(flood_rgba, extent=extent, origin="upper", zorder=3)

river_shp = DATA_DIR / "NGA_rvrsl_1m_esri.shp"
if river_shp.exists():
    gdf_riv = gpd.read_file(river_shp).to_crs("EPSG:32632")
    gdf_riv = gpd.clip(gdf_riv, gdf_aoi_utm)
    gdf_riv.plot(ax=ax, color="#29B6F6", linewidth=0.9, alpha=0.85, zorder=2)

hotspots_ll = {
    "Yola / Jimeta": (12.48, 9.23),
    "Numan": (12.03, 9.46),
    "Ibi": (9.75, 8.18),
    "Jalingo": (11.36, 8.89),
    "Wukari": (9.78, 7.87),
    "Lau": (11.27, 9.21),
}
pts = gpd.GeoDataFrame(
    {"name": list(hotspots_ll.keys())},
    geometry=[Point(xy) for xy in hotspots_ll.values()],
    crs="EPSG:4326",
).to_crs("EPSG:32632")

for _, r in pts.iterrows():
    x, y = r.geometry.x, r.geometry.y
    ax.scatter(x, y, s=36, color="#D32F2F", edgecolor="white", linewidth=0.7, zorder=5)
    ax.annotate(
        r["name"],
        (x, y),
        xytext=(5, 4),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        color="#212121",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        zorder=6,
    )

minx_u, miny_u, maxx_u, maxy_u = gdf_aoi_utm.total_bounds
ax.set_xlim(minx_u - 15000, maxx_u + 15000)
ax.set_ylim(miny_u - 15000, maxy_u + 15000)
ax.set_xlabel("Easting (m, UTM Zone 32N / EPSG:32632)", fontsize=10)
ax.set_ylabel("Northing (m, UTM Zone 32N / EPSG:32632)", fontsize=10)
ax.set_title(
    f"Multi-Temporal Sentinel-1 SAR Flood Inventory (2018–2024)\n"
    f"Cumulative Inundated Footprint: {area_km2:,.1f} km² ({share_pct:.2f}% of Basin)",
    fontsize=12,
    fontweight="bold",
    pad=10,
)
ax.grid(linestyle=":", alpha=0.4, zorder=0)

legend_handles = [
    mpatches.Patch(facecolor="#F5F5F0", edgecolor="#444444", label="Upper Benue Basin (Taraba & Adamawa)"),
    mpatches.Patch(facecolor="#0D59C7", alpha=0.85, label="SAR-Detected Flood Footprint (2018–2024)"),
    plt.Line2D([0], [0], color="#29B6F6", lw=1.5, label="Major River Network"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D32F2F", markersize=7, label="Flood-Hotspot Settlements"),
]
ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5, framealpha=0.92)

out_fig = RESULTS_DIR / "fig_flood_inventory.png"
plt.tight_layout()
plt.savefig(out_fig, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved SAR inventory map -> {out_fig}", flush=True)
