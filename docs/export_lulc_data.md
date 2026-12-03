# Dynamic World Land Cover Extraction & Export Pipeline

## Overview
This project uses Google Earth Engine (`ee`) and `geemap` to extract, clean, analyze land cover transitions, visualize, and export historical land use/land cover (LULC) classification maps for a target administrative region (default: **Rashid**).

The pipeline filters out incomplete or cloudy scenes, consolidates the original 9 Dynamic World land cover classes into 5 broader categories, detects pixel-level transitions between the earliest and latest scenes overlaid on matching-date Sentinel-2 L1C imagery, and supports batch-exporting the resulting GeoTIFF images to Google Drive.

## Prerequisites
- **Google Cloud Project:** An active GCP project registered with Google Earth Engine.
- **Python Environment:** Python 3.12+
- **Required Libraries:** `uv add earthengine-api geemap`

## Configuration
All adjustable parameters are located in the first code cell of `export_lulc_data.ipynb`:
- `GCP_PROJECT_ID`: Your Google Cloud Project ID.
- `GAUL_DATASET` / `GAUL_FILTER` / `GAUL_FILTER_VALUE`: Defines the Region of Interest (ROI) using the FAO GAUL level-2 dataset (default: `"Rashid"`).
- `DYNAMIC_WORLD_DATASET` & `SENTINEL2_L1C_DATASET`: Earth Engine dataset IDs for Dynamic World V1 (`GOOGLE/DYNAMICWORLD/V1`) and harmonized Sentinel-2 L1C (`COPERNICUS/S2_HARMONIZED`).
- `CLASS_NAMES` & `VISUALIZATION_PALETTE`: Defines the 5 grouped land cover labels (`Water`, `Vegetation`, `Built`, `Bare`, `Snow and Ice`) and their base hex color codes.
- `TRANSITION_COLOR_MAP`: Maps two-digit transition codes (`first_class * 10 + last_class`, e.g., `23` for Vegetation to Built) to distinct hex colors for change rendering.
- `GOOGLE_DRIVE_EXPORT_FOLDER`: The target folder name in your Google Drive for exported imagery (default: `"Rashid"`).

## Pipeline Workflow
1. **Authentication:** Connects to Google Earth Engine using your GCP credentials.
2. **ROI Extraction:** Fetches the administrative boundary geometry and calculates the geographic centroid for **Rashid** to center the interactive map.
3. **Image Filtering & Preprocessing:**
   - Selects images that completely cover the ROI (`filter(ee.Filter.contains(".geo", ...))`).
   - Clips images to the exact ROI boundary.
   - Remaps the 9 raw Dynamic World classes into 5 simplified classes (`1`–`5`).
   - Discards any scenes containing masked or missing pixels inside the ROI.
   - Deduplicates scenes so only one image per calendar date (`YYYY-MM-dd`) is retained.
4. **Change Detection & Visualization:**
   - Identifies the earliest and latest valid Dynamic World scenes by `system:time_start` and encodes changed pixels as `first_class * 10 + last_class` while masking unchanged pixels.
   - Computes a 10 m frequency histogram across the ROI and filters out minor noise below 100 pixels.
   - Fetches the Sentinel-2 L1C image matching the latest Dynamic World date (`B4`, `B3`, `B2` true-color RGB) clipped to the ROI.
   - Renders the Sentinel-2 L1C base layer, observed land cover transitions, white ROI boundary, and `"Land Cover Changes"` legend on an interactive `geemap` canvas.
5. **Batch Export (Optional):** Exports the cleaned `ImageCollection` to Google Drive when the `geemap.ee_export_image_collection_to_drive(...)` call in Section 7 is uncommented.
