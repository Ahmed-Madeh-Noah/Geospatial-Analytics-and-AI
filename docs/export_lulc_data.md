# Dynamic World Land Cover Extraction & Export Pipeline

## Overview
This project uses Google Earth Engine (`ee`) and `geemap` to extract, clean, visualize, and export historical land use/land cover (LULC) classification maps for a specific administrative region (default: **Shibin Al-Kum**). 

The pipeline filters out incomplete or cloudy scenes, consolidates the original 9 Dynamic World land cover classes into 5 broader categories, previews the output on an interactive map, and batch-exports the resulting GeoTIFF images to Google Drive.

## Prerequisites
* **Google Cloud Project:** An active GCP project registered with Google Earth Engine.
* **Python Environment:** Python 3.12+
* **Required Libraries:** `uv add earthengine-api geemap`

## Configuration
All adjustable parameters are located in the first cell of the notebook:
* `GCP_PROJECT_ID`: Your Google Cloud Project ID.
* `GAUL_DATASET` / `GAUL_FILTER` / `GAUL_FILTER_VALUE`: Defines the Region of Interest (ROI) using the FAO GAUL dataset.
* `CLASS_NAMES` & `VISUALIZATION_PALETTE`: Defines the 5 grouped land cover labels and their hex color codes for map rendering.
* `GOOGLE_DRIVE_EXPORT_FOLDER`: The target folder name in your Google Drive for exported imagery.

## Pipeline Workflow
1. **Authentication:** Connects to Google Earth Engine using your GCP credentials.
2. **ROI Extraction:** Fetches the boundary geometry and calculates the map center (centroid) for Shibin Al-Kum.
3. **Image Filtering & Preprocessing:**
    * Selects images that completely cover the ROI (`filter(ee.Filter.contains(...))`).
    * Clips images to the exact boundary.
    * Remaps the 9 raw classes into 5 simplified classes.
    * Removes any scenes containing masked/missing pixels inside the ROI.
    * Deduplicates images so only one image per calendar date (`YYYY-MM-dd`) is kept.
4. **Visualization:** Renders the first valid image on an interactive `geemap` canvas with a custom legend.
5. **Batch Export:** Exports the entire cleaned `ImageCollection` (744 images) to Google Drive.
