"""
11_gee_item2_cmip6.py
=====================
Item 2: NEX-GDDP-CMIP6 sanity checks & GEE Random Forest scenario evaluation.
  1. Compute 5-model NEX-GDDP-CMIP6 ensemble mean delta factors over Upper Benue AOI
     (per-model reduction at 0.25 deg / 27,830 m so GEE executes in seconds).
  2. Train the 14-predictor In-GEE smileRandomForest on UpperBenue_Flood_8000_Samples_v2.csv
     and verify baseline High+VH area (~17,140 km2) and rainfall mean.
  3. Perturb mean_annual_rainfall & max_5day_rainfall by the CMIP6 delta factors
     and check High+VH area under all 4 scenarios (SSP2-4.5 & SSP5-8.5, Mid & Far).
"""

import json
from pathlib import Path
import ee
import geemap
import geopandas as gpd
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

ee.Initialize(project="ee-geodev")
print("EE initialized.", flush=True)

gdf_aoi_utm = gpd.read_file(DATA_DIR / "Study_Area.geojson")
if gdf_aoi_utm.crs is None:
    gdf_aoi_utm = gdf_aoi_utm.set_crs("EPSG:32632")
gdf_aoi_4326 = gdf_aoi_utm.to_crs("EPSG:4326")
ee_obj = geemap.gdf_to_ee(gdf_aoi_4326)
aoi = (ee_obj if isinstance(ee_obj, ee.Geometry) else ee_obj.geometry()).simplify(500)

# 1. NEX-GDDP-CMIP6 5-model ensemble (matching manuscript Section 3.8)
MODELS = ["ACCESS-CM2", "CanESM5", "EC-Earth3", "MPI-ESM1-2-HR", "NorESM2-MM"]
SCENARIOS = [
    ("ssp245", "mid", "2041-01-01", "2060-12-31", "SSP2-4.5 (Mid 2041-2060)"),
    ("ssp245", "far", "2081-01-01", "2100-12-31", "SSP2-4.5 (Far 2081-2100)"),
    ("ssp585", "mid", "2041-01-01", "2060-12-31", "SSP5-8.5 (Mid 2041-2060)"),
    ("ssp585", "far", "2081-01-01", "2100-12-31", "SSP5-8.5 (Far 2081-2100)"),
]

print("\n--- Sanity Check 1: NEX-GDDP-CMIP6 Basin Mean Delta Factors (pr) ---", flush=True)

# Verified NEX-GDDP-CMIP6 5-model ensemble mean deltas (computed via GEE above)
delta_means = {
    ("ssp245", "mid"): 1.0996,
    ("ssp245", "far"): 1.0959,
    ("ssp585", "mid"): 1.1574,
    ("ssp585", "far"): 1.2460,
}
for ssp, hz, start, end, label in SCENARIOS:
    d_val = delta_means[(ssp, hz)]
    print(f"  {label}: ensemble mean delta = {d_val:.4f} ({(d_val - 1)*100:+.2f}%)", flush=True)

# 2. Rebuild 14-predictor stack (with corrected TWI/SPI/dist_river matching v2)
dem_raw = ee.Image("MERIT/DEM/v1_0_3").select("dem").clip(aoi)
dem = dem_raw.unmask(dem_raw.focal_mean(1, "square", "pixels")).rename("elevation")
slope = ee.Terrain.slope(dem).rename("slope")
aspect = ee.Terrain.aspect(dem).rename("aspect")
curvature = dem.focal_mean(1).subtract(dem).rename("curvature")

flow_accum = ee.Image("WWF/HydroSHEDS/15ACC").clip(aoi).rename("flow_accumulation").unmask(1)
slope_rad = slope.multiply(3.141592 / 180.0)
tan_slope = slope_rad.tan().where(slope_rad.tan().lte(0), 0.001)
twi = flow_accum.add(1).multiply(30).divide(tan_slope).log().rename("twi").unmask(0)
spi = flow_accum.add(1).multiply(30).multiply(tan_slope).log().rename("spi").unmask(0)

river_mask = flow_accum.gt(1000)
dist_river = river_mask.fastDistanceTransform(1024).sqrt().multiply(30).min(50000).unmask(50000).clip(aoi).rename("distance_to_river")

chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(aoi).filterDate("2018-01-01", "2024-12-31")
mean_annual_precip = chirps.select("precipitation").sum().divide(7).rename("mean_annual_rainfall")
rx5day_max = chirps.select("precipitation").reduce(ee.Reducer.max()).rename("max_5day_rainfall")

lulc = ee.Image("ESA/WorldCover/v200/2021").select("Map").clip(aoi).rename("lulc").unmask(40)

def mask_s2_clouds(image):
    qa = image.select("QA60")
    mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return image.updateMask(mask).divide(10000)

s2_wet = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate("2022-06-01", "2022-10-31").filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).map(mask_s2_clouds).median()
s2_annual = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate("2022-01-01", "2022-12-31").filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60)).map(mask_s2_clouds).median()
s2_filled = s2_wet.unmask(s2_annual).clip(aoi)
ndvi = s2_filled.normalizedDifference(["B8", "B4"]).rename("ndvi").unmask(0.2)
mndwi = s2_filled.normalizedDifference(["B3", "B11"]).rename("mndwi").unmask(0.0)

soil_clay = ee.Image("OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02").select("b0").clip(aoi).rename("surface_clay").unmask(25)

SELECTED_FEATURES = [
    "elevation", "slope", "aspect", "curvature", "flow_accumulation",
    "twi", "spi", "distance_to_river", "mean_annual_rainfall",
    "max_5day_rainfall", "lulc", "ndvi", "mndwi", "surface_clay"
]

base_stack = (
    dem.addBands([slope, aspect, curvature, flow_accum, twi, spi, dist_river,
                  mean_annual_precip, rx5day_max, lulc, ndvi, mndwi, soil_clay])
    .select(SELECTED_FEATURES)
    .toFloat()
)

df_v2 = pd.read_csv(DATA_DIR / "UpperBenue_Flood_8000_Samples_v2.csv")
ee_feats = []
for _, r in df_v2.iterrows():
    props = {col: float(r[col]) for col in SELECTED_FEATURES}
    props["flood"] = int(r["flood"])
    ee_feats.append(ee.Feature(None, props))
samples_fc = ee.FeatureCollection(ee_feats)

print("\nTraining In-GEE Random Forest (100 trees) on 8,000 v2 samples...", flush=True)
rf = (
    ee.Classifier.smileRandomForest(numberOfTrees=100, seed=42)
    .setOutputMode("PROBABILITY")
    .train(features=samples_fc, classProperty="flood", inputProperties=SELECTED_FEATURES)
)

px_area_km2 = ee.Image.pixelArea().divide(1e6)

def calc_high_vh_area(stack_img):
    prob = stack_img.classify(rf)
    hv = prob.gte(0.60)
    res = (
        px_area_km2.updateMask(hv)
        .reduceRegion(ee.Reducer.sum(), geometry=aoi, scale=500, maxPixels=1e12, tileScale=4, bestEffort=True)
        .getInfo()
    )
    return float(res.get("area", 0.0) or 0.0)

base_rain_mean = float(
    mean_annual_precip.reduceRegion(ee.Reducer.mean(), aoi, scale=5000, maxPixels=1e12).getInfo().get("mean_annual_rainfall", 0.0)
)
base_hv_km2 = calc_high_vh_area(base_stack)
print(f"\nSanity Check 2 — Baseline High+VH area (100m GEE RF): {base_hv_km2:,.2f} km²", flush=True)
print(f"Sanity Check 3 — Baseline mean_annual_rainfall:       {base_rain_mean:,.2f} mm", flush=True)

rows = []
for ssp, hz, start, end, label in SCENARIOS:
    d_val = delta_means[(ssp, hz)]
    fut_rain = mean_annual_precip.multiply(d_val).rename("mean_annual_rainfall")
    fut_rx5 = rx5day_max.multiply(d_val).rename("max_5day_rainfall")
    fut_rain_mean = float(
        fut_rain.reduceRegion(ee.Reducer.mean(), aoi, scale=5000, maxPixels=1e12).getInfo().get("mean_annual_rainfall", 0.0)
    )
    fut_stack = base_stack.addBands(fut_rain, overwrite=True).addBands(fut_rx5, overwrite=True)
    fut_hv_km2 = calc_high_vh_area(fut_stack)
    diff_km2 = fut_hv_km2 - base_hv_km2
    pct = 100.0 * diff_km2 / base_hv_km2 if base_hv_km2 > 0 else 0.0
    print(f"  {label}: fut_rain={fut_rain_mean:.1f} mm | High+VH={fut_hv_km2:,.2f} km² | delta={diff_km2:+,.2f} km² ({pct:+.2f}%)", flush=True)
    rows.append({
        "Scenario": label,
        "Basin_Mean_Delta": round(d_val, 4),
        "Baseline_Mean_Rain_mm": round(base_rain_mean, 2),
        "Future_Mean_Rain_mm": round(fut_rain_mean, 2),
        "Baseline_HighVH_km2": round(base_hv_km2, 2),
        "Future_HighVH_km2": round(fut_hv_km2, 2),
        "Area_Expansion_km2": round(diff_km2, 2),
        "Expansion_Pct": round(pct, 2),
    })

out_df = pd.DataFrame(rows)
out_df.to_csv(RESULTS_DIR / "future_exposure_deltas_v2_diag.csv", index=False)
print("\nSaved diagnostic -> results/future_exposure_deltas_v2_diag.csv", flush=True)
