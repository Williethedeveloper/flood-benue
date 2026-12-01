# Explainable GeoAI Framework for Transboundary Dam-Driven Flood Susceptibility and Exposure Mapping in the Upper Benue Basin, Nigeria

[![Python](https://img.shields.io/badge/Python-%3E%3D3.11-blue.svg)](https://www.python.org/)
[![Package Manager](https://img.shields.io/badge/uv-managed-blueviolet.svg)](https://docs.astral.sh/uv/)
[![Target Journal](https://img.shields.io/badge/Journal-Natural%20Hazards%20(Springer)-green.svg)]()

Reproducible geospatial machine learning and explainable AI (XAI) pipeline for flood susceptibility mapping, 37-LGA population exposure assessment, and CMIP6 climate-forcing diagnostics across **Taraba and Adamawa States (Upper Benue Basin, Nigeria)**.

**Authors:**
- **Temitope Benedict Waheeb**¹\* (*Bherney Spatial Consult, Ibadan; Department of Geographic Information Systems, University of Ibadan, Nigeria*) — `waheebtemitope@gmail.com`
- **Williams Omotayo Adaji-Agbane**² (*Anadata Technologies, Lagos; TETFund Center of Excellence in Computational Intelligence Research, University of Uyo, Nigeria*) — `williamsadaji2017@gmail.com`

---

## Overview

Flooding in the Upper Benue Basin is driven by intense seasonal Sudan-Guinea savanna rainfall compounded by transboundary water releases from the **Lagdo Dam** in northern Cameroon. This repository implements a reproducible GeoAI workflow integrating **Google Earth Engine (GEE)**, **Python** (`CatBoost`, `XGBoost`, `TabNet`, `SHAP`, `PyALE`), and **QGIS**:

1. **Multi-temporal SAR Flood Inventory (2018–2024):** Built from Sentinel-1 GRD VV backscatter across five flood events (August 2018, September 2019, September 2020, September 2022, September 2024) in `EPSG:32632` (30 m), covering **`4,405.7 km²`** (**`4.55%`** of the `96,771.54 km²` basin; `4,895,242` flooded pixels).
2. **Conditioning Factor Assembly & VIF Filtering:** 15 candidate predictors at 30 m resolution (MERIT Hydro DEM, HydroSHEDS, CHIRPS v2.0, ESA WorldCover, Sentinel-2 SR, ISRIC SoilGrids). Multicollinearity screening (`VIF > 10`) drops `surface_sand`, retaining **14 predictors**. In `UpperBenue_Flood_8000_Samples_v2.csv`, `twi` and `spi` use the standard natural-log transform and `distance_to_river` is capped at `50,000 m`.
3. **Model Benchmarking (Held-Out, Repeated K-Fold & Spatial Block CV):**
   - **Stratified 70/30 Held-Out (`n_test = 2,400`):**
     - **CatBoost:** AUC = `0.9521`, Accuracy = `0.8750`, F1 = `0.8705`
     - **XGBoost:** AUC = `0.9536`, Accuracy = `0.8738`, F1 = `0.8697`
     - **TabNet:** AUC = `0.9271`, Accuracy = `0.8479`, F1 = `0.8383`
   - **Repeated Stratified 5×3 K-Fold CV (15 folds):** CatBoost AUC = `0.9514 ± 0.0056`, XGBoost AUC = `0.9526 ± 0.0051`
   - **Spatial Block 5-Fold CV (~25 km grid, 158 blocks):** CatBoost AUC = `0.9451 ± 0.0111`, XGBoost AUC = `0.9456 ± 0.0112`
4. **Explainable AI (SHAP + ALE):** Identifies `distance_to_river`, `elevation`, `twi`/`slope`, `lulc`, and `surface_clay` as dominant drivers, with sharp susceptibility thresholds below ~250 m elevation and within ~3.0 km of mainstem channels.
5. **Susceptibility Mapping & 37-LGA Population Exposure:**
   - **Baseline High + Very High susceptibility:** `17,139.68 km²` (`17.71%` of the `96,771.54 km²` basin).
   - **Full 37-LGA `GHS-POP 2020` Sweep (masked strictly to High + Very High pixels):** **`1,595,760`** exposed residents out of `7,977,463` total basin population (led by Gassol `205,130`, Yola South `140,644`, Karim Lamido `133,621`, Ibi `91,745`, and Numan `88,479`).
6. **NEX-GDDP-CMIP6 Climate Diagnostic:** Five-model ensemble (`ACCESS-CM2`, `CanESM5`, `EC-Earth3`, `MPI-ESM1-2-HR`, `NorESM2-MM`) projects basin-mean precipitation increases of `+9.96%` (`SSP2-4.5 Mid`), `+9.59%` (`SSP2-4.5 Far`), `+15.74%` (`SSP5-8.5 Mid`), and `+24.60%` (`SSP5-8.5 Far`). Diagnostic GEE Random Forest re-inference (`future_exposure_deltas_v2_diag.csv`) confirms that static spatial ML classifiers exhibit negative areal shifts (`-4.13%` to `-8.77%`) under uniform rainfall scaling due to upland orographic rainfall confounding on the Mambilla Plateau.

---

## Repository Structure

```text
Upper_Benue/
├── data/
│   ├── UpperBenue_Flood_8000_Samples.csv     # Original 8,000 stratified samples
│   ├── UpperBenue_Flood_8000_Samples_v2.csv  # Corrected samples (log TWI/SPI, 50 km distance cap)
│   ├── Study_Area.geojson                    # Upper Benue Basin boundary (EPSG:32632)
│   ├── upper_benue_lgas_adm2.geojson         # 37 LGA boundaries (21 Adamawa, 16 Taraba)
│   └── NGA_rvrsl_1m_esri.*                   # Nigeria river network shapefile
├── src/upper_benue/
│   ├── 01_gee_data_extraction.py             # GEE SAR flood inventory & conditioning factor extraction
│   ├── 02_model_training_and_vif.py          # VIF filtering, correlation matrix, 5-fold CV & ROC curves
│   ├── 03_shap_and_ale_analysis.py           # Global/local SHAP & Accumulated Local Effects (ALE)
│   ├── 04_spatial_prediction_and_exposure.py # State/class susceptibility breakdown
│   ├── 05_cmip6_future_projections.py        # CMIP6 scenario delta-change analysis
│   ├── 05b_riverine_delta_analysis.py        # Riverine sensitivity diagnostics
│   ├── 05c_hydro_calibrated_cmip6.py         # Hydrologically calibrated CMIP6 sensitivity run
│   ├── 06_export_geotiff_for_qgis.py         # Export susceptibility vector/raster layers
│   ├── 08_fig8_cmip6_future_susceptibility.py# Multi-panel CMIP6 projection figure (Fig. 8)
│   ├── 09_revision_items_1_6_7_8.py          # Held-out, 5x3 CV, Spatial Block CV, v2 samples, ROC & ALE
│   ├── 10a_gee_item4_lgas_ghspop.py          # 37-LGA GHS-POP 2020 High+VH masked exposure sweep
│   ├── 10b_gee_item3_sar_inventory.py        # 30 m EPSG:32632 SAR inventory export & map
│   └── 11_gee_item2_cmip6.py                 # GEE NEX-GDDP-CMIP6 delta & RF diagnostic
├── results/
│   ├── model_metrics.csv                     # Original 5-fold CV benchmark metrics
│   ├── model_metrics_heldout.csv             # Held-out 70/30 metrics (n_test = 2,400)
│   ├── model_metrics_cv.csv                  # Repeated Stratified 5x3 CV (mean +/- SD)
│   ├── model_metrics_spatial_cv.csv          # Spatial Block 5-Fold CV (~25 km grid)
│   ├── vif.csv                               # Retained 14 predictors & VIF scores
│   ├── shap_importance.csv                   # Mean |SHAP| feature rankings
│   ├── exposure_by_state.csv                 # State-level susceptibility & area totals
│   ├── exposure_by_lga.csv                   # Focal 4-LGA summary
│   ├── exposure_by_lga_full.csv              # Full 37-LGA High+VH masked GHS-POP 2020 exposure
│   ├── exposure_by_class.csv                 # Five-class basin area breakdown
│   ├── flood_inventory_area.txt              # Cumulative SAR flood inventory area & domain share
│   ├── future_exposure_deltas.csv            # CMIP6 scenario deltas
│   ├── future_exposure_deltas_v2_diag.csv    # GEE RF CMIP6 diagnostic results
│   └── fig_*.png / fig8_*.png / *_map.png    # Publication figures (300 DPI)
├── pyproject.toml                            # Project metadata & Python dependencies
├── uv.lock                                   # Locked dependency versions
└── .gitignore                                # Excludes .venv/, catboost_info/, *.qgz, and large *.tif rasters
```

> **Note on Large Rasters:** Large 30 m GeoTIFFs (`upper_benue_flood_*.tif`, `flood_inventory_30m.tif`, `ghspop_2020_100m.tif`) are excluded from Git via `.gitignore` and can be regenerated via the GEE scripts (`01`, `10a`, `10b`).

---

## Setup & Installation

This project uses [`uv`](https://docs.astral.sh/uv/) with Python `>=3.11`.

```bash
# Clone the repository
git clone https://github.com/Williethedeveloper/flood-benue.git
cd flood-benue

# Create virtual environment and install locked dependencies
uv sync
```

*(If running GEE scripts `01`, `10a`, `10b`, or `11`, authenticate Earth Engine first with `earthengine authenticate`.)*

---

## Running the Pipeline

```bash
# 1. (Optional) Extract training samples from Google Earth Engine
uv run python src/upper_benue/01_gee_data_extraction.py

# 2. VIF filtering, correlation heatmap, 5-fold CV benchmark & ROC curves
uv run python src/upper_benue/02_model_training_and_vif.py

# 3. SHAP & ALE explainability plots
uv run python src/upper_benue/03_shap_and_ale_analysis.py

# 4. Revision evaluation: v2 samples (log TWI/SPI, 50 km cap), held-out/CV/spatial-CV, ROC & ALE v2
uv run python src/upper_benue/09_revision_items_1_6_7_8.py

# 5. GEE SAR flood inventory map (EPSG:32632) & 37-LGA GHS-POP 2020 exposure sweep
uv run python src/upper_benue/10b_gee_item3_sar_inventory.py
uv run python src/upper_benue/10a_gee_item4_lgas_ghspop.py

# 6. CMIP6 scenario diagnostics & figures
uv run python src/upper_benue/11_gee_item2_cmip6.py
uv run python src/upper_benue/08_fig8_cmip6_future_susceptibility.py
```

---

## Open Data Sources

| Dataset | Use | Resolution |
|---|---|---|
| **Copernicus Sentinel-1 GRD** | Multi-temporal SAR flood inventory (2018–2024) | 10 m → 30 m |
| **MERIT Hydro DEM / HydroSHEDS** | Elevation, slope, aspect, curvature, TWI, SPI, flow accumulation, river distance | 30 m |
| **CHIRPS v2.0** | Mean annual rainfall & Rx5day (1991–2020 climatology) | ~5.5 km → 30 m |
| **ESA WorldCover v200 (2021)** | Land Use / Land Cover (LULC) | 10 m → 30 m |
| **Sentinel-2 SR Level-2A** | NDVI & MNDWI wet-season composites | 10 m → 30 m |
| **ISRIC SoilGrids v2.0** | Surface clay & sand content | 250 m → 30 m |
| **NASA NEX-GDDP-CMIP6** | 5-GCM ensemble (SSP2-4.5 & SSP5-8.5; 2041–2060 & 2081–2100) | 0.25° |
| **GHS-POP 2020 & FAO GAUL ADM2** | Gridded population exposure across all 37 LGAs | 100 m |
