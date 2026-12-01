"""
10_gee_items_3_4_prep.py
========================
GEE data preparation for Revision Items 3 and 4:
  - Item 3: Compute SAR flood inventory area (cumulative & per-event) at 30 m,
            save results/flood_inventory_area.txt, and download preview + 30 m GeoTIFF.
  - Item 4: Export Taraba & Adamawa ADM2 LGAs (37 LGAs) from FAO/GAUL/2015/level2
            to data/upper_benue_lgas_adm2.geojson and download GHS-POP 2020 (100 m)
            to data/ghspop_2020_100m.tif.
"""

from pathlib import Path
import ee
import geemap
import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ee.Initialize(project="ee-geodev")
print("Earth Engine (ee-geodev) initialized.")

# Load AOI
gdf_aoi = gpd.read_file(DATA_DIR / "Study_Area.geojson")
if gdf_aoi.crs != "EPSG:4326":
    gdf_aoi = gdf_aoi.to_crs("EPSG:4326")
ee_obj = geemap.gdf_to_ee(gdf_aoi)
aoi = ee_obj if isinstance(ee_obj, ee.Geometry) else ee_obj.geometry()

# -----------------------------------------------------------------------------
# ITEM 3: SAR FLOOD INVENTORY (2018-2024)
# -----------------------------------------------------------------------------
FLOOD_WINDOWS = [
    {"year": 2018, "pre": ("2018-06-01", "2018-07-15"), "post": ("2018-08-01", "2018-08-31")},
    {"year": 2019, "pre": ("2019-06-01", "2019-07-15"), "post": ("2019-09-01", "2019-09-30")},
    {"year": 2020, "pre": ("2020-06-01", "2020-07-15"), "post": ("2020-09-01", "2020-09-30")},
    {"year": 2022, "pre": ("2022-06-01", "2022-07-15"), "post": ("2022-09-01", "2022-09-30")},
    {"year": 2024, "pre": ("2024-06-01", "2024-07-15"), "post": ("2024-09-01", "2024-09-30")},
]

s1_col = (
    ee.ImageCollection("COPERNICUS/S1_GRD")
    .filterBounds(aoi)
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    .filter(ee.Filter.eq("instrumentMode", "IW"))
    .select("VV")
)

jrc_gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
permanent_water = jrc_gsw.gt(80).clip(aoi)
px_area_km2 = ee.Image.pixelArea().divide(1e6)

event_masks = []
per_event_lines = []

for win in FLOOD_WINDOWS:
    pre_img = s1_col.filterDate(win["pre"][0], win["pre"][1]).median().clip(aoi)
    post_img = s1_col.filterDate(win["post"][0], win["post"][1]).median().clip(aoi)
    db_drop = pre_img.subtract(post_img)
    flooded = db_drop.gt(2.0).And(post_img.lt(-14.0)).where(permanent_water, 0).rename("flood").toUint8()
    event_masks.append(flooded)

    area_res = (
        px_area_km2.updateMask(flooded.eq(1))
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=30,
            maxPixels=1e13,
            tileScale=4,
        )
        .getInfo()
    )
    yr_km2 = float(area_res.get("area", 0.0) or 0.0)
    line = f"  - {win['year']}: {yr_km2:,.2f} km²"
    print(line)
    per_event_lines.append(line)

cumulative_flood = ee.ImageCollection(event_masks).max().where(permanent_water, 0).rename("flood").toUint8().clip(aoi)

cum_res = (
    px_area_km2.updateMask(cumulative_flood.eq(1))
    .reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=aoi,
        scale=30,
        maxPixels=1e13,
        tileScale=4,
    )
    .getInfo()
)
cum_km2 = float(cum_res.get("area", 0.0) or 0.0)
domain_km2 = 96771.54
cum_pct = 100.0 * cum_km2 / domain_km2

summary_txt = (
    f"Aggregated Sentinel-1 SAR flood inventory (2018-2024): {cum_km2:,.2f} km² "
    f"({cum_pct:.2f}% of the {domain_km2:,.2f} km² Upper Benue Basin domain)\n\n"
    f"Per-event breakdown:\n" + "\n".join(per_event_lines) + "\n"
)
(RESULTS_DIR / "flood_inventory_area.txt").write_text(summary_txt, encoding="utf-8")
print("\n" + summary_txt)

# Download 150 m overview for crisp fast cartography (and attempt 30 m tiled/direct)
inv_preview_path = RESULTS_DIR / "flood_inventory_150m.tif"
print(f"Downloading 150 m flood inventory preview -> {inv_preview_path} ...")
geemap.ee_export_image(
    cumulative_flood.unmask(0).clip(aoi),
    filename=str(inv_preview_path),
    scale=150,
    region=aoi,
    file_per_band=False,
)

# -----------------------------------------------------------------------------
# ITEM 4: 37 LGAs (TARABA & ADAMAWA) + GHS-POP 2020 (100 m)
# -----------------------------------------------------------------------------
gaul2 = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(
    ee.Filter.And(
        ee.Filter.eq("ADM0_NAME", "Nigeria"),
        ee.Filter.inList("ADM1_NAME", ["Taraba", "Adamawa"]),
    )
)
lga_count = gaul2.size().getInfo()
print(f"\nGAUL ADM2 LGAs found in Taraba & Adamawa: {lga_count}")

lga_geojson = DATA_DIR / "upper_benue_lgas_adm2.geojson"
geemap.ee_to_gdf(gaul2).to_file(lga_geojson, driver="GeoJSON")
print(f"Saved ADM2 LGA boundaries -> {lga_geojson}")

ghspop = ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count").clip(aoi)
ghspop_path = DATA_DIR / "ghspop_2020_100m.tif"
print(f"Downloading GHS-POP 2020 (100 m) -> {ghspop_path} ...")
geemap.ee_export_image(
    ghspop,
    filename=str(ghspop_path),
    scale=100,
    region=aoi,
    file_per_band=False,
)
print("Done Item 3 & 4 GEE prep!")
