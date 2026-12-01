"""
10a_gee_item4_lgas_ghspop.py
============================
Item 4: Fetch Taraba & Adamawa ADM2 LGAs (37 LGAs) from FAO/GAUL/2015/level2
and compute GHS-POP 2020 exposed population masked strictly to High+Very High
susceptibility pixels [4, 5] in results/upper_benue_flood_susceptibility_5classes_30m.tif.

Outputs:
  - data/upper_benue_lgas_adm2.geojson
  - results/exposure_by_lga_full.csv (37 rows)
"""

from pathlib import Path
import ee
import geemap
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

ee.Initialize(project="ee-geodev")
print("EE initialized.", flush=True)

# 1. Fetch 37 LGAs (Taraba & Adamawa) from FAO/GAUL/2015/level2
lga_geojson = DATA_DIR / "upper_benue_lgas_adm2.geojson"
gaul2 = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(
    ee.Filter.And(
        ee.Filter.eq("ADM0_NAME", "Nigeria"),
        ee.Filter.inList("ADM1_NAME", ["Taraba", "Adamawa"]),
    )
)
gdf_lga = geemap.ee_to_gdf(gaul2)
print(f"LGAs fetched: {len(gdf_lga)} (States: {gdf_lga['ADM1_NAME'].value_counts().to_dict()})", flush=True)
gdf_lga.to_file(lga_geojson, driver="GeoJSON")

# 2. Compute GHS-POP 2020 exposed population masked to High+VH directly in GEE per LGA
#    OR download GHS-POP 2020? Even better: compute both High+VH area locally from
#    results/upper_benue_flood_susceptibility_5classes_30m.tif (exact 30m raster!)
#    AND download GHS-POP 2020 (or use GEE reduceRegions on GHS-POP 2020).
#    Wait: let's download GHS-POP 2020 (100 m, clipped to simplified AOI) locally so
#    we can mask it strictly against the local 30m susceptibility raster!
gdf_aoi = gpd.read_file(DATA_DIR / "Study_Area.geojson")
if gdf_aoi.crs != "EPSG:4326":
    gdf_aoi = gdf_aoi.to_crs("EPSG:4326")
ee_obj = geemap.gdf_to_ee(gdf_aoi)
aoi = (ee_obj if isinstance(ee_obj, ee.Geometry) else ee_obj.geometry()).simplify(500)

ghspop_path = DATA_DIR / "ghspop_2020_100m.tif"
if not ghspop_path.exists():
    import requests
    from rasterio.merge import merge as rio_merge
    print("Downloading GHS-POP 2020 (100m, float32) in 4 tiles via getDownloadURL...", flush=True)
    ghspop = ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count").toFloat()
    minx, miny, maxx, maxy = gdf_aoi.total_bounds
    midx, midy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    tile_boxes = [
        ee.Geometry.Rectangle([minx, miny, midx, midy]),
        ee.Geometry.Rectangle([midx, miny, maxx, midy]),
        ee.Geometry.Rectangle([minx, midy, midx, maxy]),
        ee.Geometry.Rectangle([midx, midy, maxx, maxy]),
    ]
    tile_files = []
    for idx, tbox in enumerate(tile_boxes):
        tf = DATA_DIR / f"_tmp_ghspop_tile_{idx}.tif"
        url = ghspop.getDownloadURL({
            "scale": 100,
            "region": tbox,
            "format": "GEO_TIFF",
            "crs": "EPSG:4326",
        })
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        tf.write_bytes(resp.content)
        print(f"  Tile {idx+1}/4: {len(resp.content):,} bytes", flush=True)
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
    with rasterio.open(ghspop_path, "w", **out_meta) as dest:
        dest.write(mosaic)
    for s in srcs:
        s.close()
    for tf in tile_files:
        tf.unlink(missing_ok=True)
    print(f"Saved merged GHS-POP 2020 -> {ghspop_path}", flush=True)

# 3. Local zonal sweep over all 37 LGAs masking GHS-POP to High+VH [4, 5]
sus_path = RESULTS_DIR / "upper_benue_flood_susceptibility_5classes_30m.tif"
PX_AREA_KM2 = 0.0008842  # validated 30m pixel area at ~8.5 deg N

if gdf_lga.crs != "EPSG:4326":
    gdf_lga = gdf_lga.to_crs("EPSG:4326")

from rasterio.warp import reproject, Resampling

rows = []
with rasterio.open(sus_path) as sus_src, rasterio.open(ghspop_path) as pop_src:
    for _, row in gdf_lga.iterrows():
        geom = [row.geometry.__geo_interface__]
        try:
            s_arr, s_trans = mask(sus_src, geom, crop=True, nodata=0)
        except ValueError:
            continue
        s = s_arr[0]

        # Reproject / resample susceptibility High+VH mask onto the 100m pop crop grid
        # so population is summed ONLY for 100m cells whose center/majority is High+VH!
        p_arr, p_trans = mask(pop_src, geom, crop=True, nodata=-9999.0)
        p = p_arr[0]

        hv_on_pop = np.zeros_like(p, dtype=np.uint8)
        hv_30m = np.isin(s, [4, 5]).astype(np.uint8)
        reproject(
            source=hv_30m,
            destination=hv_on_pop,
            src_transform=s_trans,
            src_crs=sus_src.crs,
            dst_transform=p_trans,
            dst_crs=pop_src.crs,
            resampling=Resampling.nearest,
        )

        valid_pop = (p > 0) & (hv_on_pop == 1)
        exposed_pop = float(p[valid_pop].sum())
        total_lga_pop = float(p[p > 0].sum())

        high_km2 = float((s == 4).sum() * PX_AREA_KM2)
        vhigh_km2 = float((s == 5).sum() * PX_AREA_KM2)
        hv_km2 = high_km2 + vhigh_km2
        tot_km2 = float((s > 0).sum() * PX_AREA_KM2)

        rows.append({
            "State": row["ADM1_NAME"],
            "LGA": row["ADM2_NAME"],
            "High_km2": round(high_km2, 2),
            "VeryHigh_km2": round(vhigh_km2, 2),
            "High_VeryHigh_km2": round(hv_km2, 2),
            "Total_Area_km2": round(tot_km2, 2),
            "High_VeryHigh_Pct": round(100.0 * hv_km2 / tot_km2, 2) if tot_km2 > 0 else 0.0,
            "Exposed_Population_HighVH": round(exposed_pop),
            "Total_LGA_Population_GHSPOP": round(total_lga_pop),
        })

out = pd.DataFrame(rows).sort_values("Exposed_Population_HighVH", ascending=False)
out_path = RESULTS_DIR / "exposure_by_lga_full.csv"
out.to_csv(out_path, index=False)
print(f"\nSaved {len(out)}-LGA exposure sweep -> {out_path}", flush=True)
print(f"Basin-wide Exposed Population (High+VH masked): {out['Exposed_Population_HighVH'].sum():,.0f}", flush=True)
print(f"Basin-wide Total GHS-POP 2020:                  {out['Total_LGA_Population_GHSPOP'].sum():,.0f}", flush=True)
print("\nTop 10 LGAs by Exposed Population (High+VH):")
print(out.head(10).to_string(index=False), flush=True)
