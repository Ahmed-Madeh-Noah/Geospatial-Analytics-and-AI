# Rashid PoC PyTorch DataLoaders & CRNN Training Guide

## Overview
`geospatial_analytics_and_ai.rashid_poc` provides PyTorch `Dataset` and `DataLoader` pipelines for spatiotemporal land-use/land-cover (LULC) forecasting over **Rashid, Egypt** using the Dynamic World GeoTIFF time series exported into `data/rashid_poc/`.

Each GeoTIFF is a single-band `uint8` raster of size `2745 × 1848` (Sentinel-2 tile `T36RTV`, 10 m resolution, UTM zone 36N) spanning **204 scenes** from **2015-08-16 to 2026-11-18**. Roughly **37.77%** (`1,915,810` pixels) of the bounding grid falls inside the Rashid Region of Interest (ROI); the remaining `0` pixels sit outside the administrative boundary.

## Environment Setup
PyTorch (CUDA `cu130` on Windows/Linux), NumPy, Pillow, and `pytest` are declared in [pyproject.toml](../pyproject.toml):

```powershell
uv sync
```

Verify the setup and run the starter walkthrough:

```powershell
uv run python -m geospatial_analytics_and_ai.rashid_poc.main
```

## Quick Start for CRNN Modeling
Use `RashidDataConfig` and `create_rashid_dataloaders` to build chronological train/val/test DataLoaders:

```python
import torch
import torch.nn as nn

from geospatial_analytics_and_ai.rashid_poc import (
    NUM_CLASSES,
    TARGET_IGNORE_INDEX,
    RashidDataConfig,
    create_rashid_dataloaders,
)

cfg = RashidDataConfig(
    seq_len=6,              # Past frames per sequence
    pred_horizon=1,         # 1 for next-frame prediction; >1 for multi-step forecasting
    patch_size=256,         # Spatial patch size
    train_patch_stride=128, # Optional 50% overlap for more training patches (None => 256)
    batch_size=8,
    num_workers=2,          # Safe on Windows with lazy per-worker LRU frame cache
)
loaders = create_rashid_dataloaders(cfg)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_weights = loaders.datasets.train.compute_class_weights(strategy="sqrt_inverse").to(device)
criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    ignore_index=TARGET_IGNORE_INDEX,  # -100 ignores out-of-ROI / NoData pixels
)

for batch in loaders.train:
    inputs = batch["inputs"].to(device, non_blocking=True)                   # (B, T, 5, H, W)
    targets = batch["targets"].to(device, non_blocking=True)                 # (B, H, W)
    in_time = batch["input_time_features"].to(device, non_blocking=True)     # (B, T, 4)
    tgt_time = batch["target_time_features"].to(device, non_blocking=True)   # (B, 4)
    ...
```

A runnable end-to-end starter skeleton (`TimeConditionedCRNNStarter`) is provided in [main.py](../src/geospatial_analytics_and_ai/rashid_poc/main.py).

## Class Mapping & Excluding Non-ROI Pixels (`0`)
Raw pixel values `0` represent pixels outside the Rashid ROI (as well as rare single-scene masked pixels) and are excluded from training:

| Raw GeoTIFF Value | Land Cover Class | Model Input One-Hot (`inputs`) | Target Value (`targets`) | Observed Valid Share (204 scenes) |
| :--- | :--- | :--- | :--- | :--- |
| `0` | Outside ROI / NoData | `[0, 0, 0, 0, 0]` (zero vector) | `-100` (`TARGET_IGNORE_INDEX`) | — |
| `1` | Water | `[1, 0, 0, 0, 0]` | `0` | ~9.78% |
| `2` | Vegetation (Trees, Grass, Flooded Veg, Crops, Shrub/Scrub) | `[0, 1, 0, 0, 0]` | `1` | ~67.48% |
| `3` | Built | `[0, 0, 1, 0, 0]` | `2` | ~16.74% |
| `4` | Bare | `[0, 0, 0, 1, 0]` | `3` | ~5.91% |
| `5` | Snow and Ice | `[0, 0, 0, 0, 1]` | `4` | ~0.09% |

* **Why class weighting matters:** Vegetation dominates (~67.5%) while Bare (~5.9%), Water (~9.8%), Built (~16.7%), and rare Snow/Ice (~0.09%) are heavily imbalanced. Calling `loaders.datasets.train.compute_class_weights(...)` computes normalized weights strictly on the training split (supporting `"sqrt_inverse"`, `"inverse"`, and `"median_frequency"`).
* **Optional 6th ROI channel:** Set `include_roi_channel=True` in `RashidDataConfig` to append a binary ROI indicator channel (`inputs` becomes `(B, T, 6, H, W)`), or read `batch["input_roi_mask"]` directly.
* **Loss masking:** Passing `ignore_index=TARGET_IGNORE_INDEX` (`-100`) to `nn.CrossEntropyLoss` ensures out-of-ROI pixels contribute zero loss and zero gradient.

## Batch Dictionary Reference
When `pred_horizon=1` and `squeeze_single_horizon=True` (default):

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `inputs` | `(B, T, C, H, W)` | `float32` | One-hot LULC maps (`C=5`, or `6` if `include_roi_channel=True`). |
| `input_roi_mask` | `(B, T, H, W)` | `bool` | `True` for valid in-ROI pixels (`raw != 0`). |
| `targets` | `(B, H, W)` | `int64` | Target class IDs in `{0..4}`, or `-100` outside ROI. |
| `target_roi_mask` | `(B, H, W)` | `bool` | `True` for valid in-ROI target pixels. |
| `input_dt_days` | `(B, T)` | `float32` | Days elapsed from previous input frame (`0.0` at `t=0`). |
| `target_dt_days` | `(B,)` | `float32` | Lead time in days from the last input frame `t=T-1` to the target frame. |
| `input_time_features` | `(B, T, 4)` | `float32` | Per-step `[dt_norm, log_dt_norm, doy_sin, doy_cos]`. |
| `target_time_features` | `(B, 4)` | `float32` | Target `[lead_dt_norm, log_lead_dt_norm, doy_sin, doy_cos]`. |
| `input_timestamps` | `(B, T)` | `int64` | UTC acquisition Unix epoch seconds parsed from filenames. |
| `target_timestamps` | `(B,)` | `int64` | Target UTC acquisition Unix epoch seconds. |
| `patch_bbox` | `(B, 4)` | `int64` | Full-grid bounding box `[y0, x0, y1, x1]` for map stitching. |

When `pred_horizon > 1` (or `squeeze_single_horizon=False`), target tensors include the horizon axis `(B, pred_horizon, ...)`.

## Handling Irregular Time Intervals
Filenames follow `<acquisition>_<product>_<tile>.tif` (e.g., `20150816T084006_20150816T084929_T36RTV.tif`). The acquisition intervals across the 204 scenes are **highly irregular**:
- **Minimum gap:** ~2.0 days
- **Median gap:** ~10.0 days
- **Mean gap:** ~20.26 days
- **Maximum gap:** ~150.0 days

Because steps are non-uniform and Rashid exhibits strong agricultural seasonality (crops vs. bare soil), `RashidSequenceDataset` exposes both exact gaps and cyclical day-of-year features:
1. **Recurrent state conditioning:** Pass `input_time_features[:, t]` into each CRNN step (e.g., concatenated spatial maps, FiLM scale/shift modulation, or time-decay gating such as $\exp(-\gamma \cdot \Delta t)$ using `input_dt_days`).
2. **Decoder lead-time conditioning:** Condition the final prediction head on `target_time_features` (or `target_dt_days`) so the model predicts land cover specifically for the requested future timestamp and season.
3. **Optional gap filtering:** Set `max_target_gap_days` in `RashidDataConfig` if you want to drop training windows whose forecast lead time exceeds a chosen threshold (e.g., `60.0` days).

## Chronological Splits & Spatial Tiling
- **Zero temporal leakage:** Frames are sorted chronologically and split `70% / 15% / 15%` (`142` train / `31` val / `31` test frames). With `allow_prior_context=True` (default), validation and test targets lie strictly inside their respective date ranges while drawing historical inputs from preceding frames (rolling forecast origin). Set `allow_prior_context=False` to isolate even input context frames within each split.
- **ROI-filtered patching:** Full `2745 × 1848` rasters are tiled into `patch_size` windows (`cover_edges=True` clamps final boundary tiles so right/bottom edges are not lost). Patches with valid ROI coverage below `min_roi_fraction` (default `0.05`) are excluded.
- **Full-map reconstruction:** During validation/test inference, use `batch["patch_bbox"]` (`[y0, x0, y1, x1]`) to stitch predicted patch logits back onto the `2745 × 1848` canvas.
- **4 GB GPU tips:** On laptop GPUs such as the RTX 3050 (4 GB VRAM), start with `batch_size=4..8`, `patch_size=256`, `torch.amp.autocast("cuda")`, and `num_workers=2` (the dataset uses a pickling-safe per-worker LRU cache so Windows `spawn` workers do not duplicate the entire stack on startup).

## Module Layout & Tests
Inside `src/geospatial_analytics_and_ai/rashid_poc/`:
- `constants.py` — class IDs, names, `TARGET_IGNORE_INDEX = -100`, default paths/scales.
- `metadata.py` — filename timestamp parser, uniform-shape discovery, interval stats, chronological splitting.
- `tiling.py` — ROI footprint computation and integral-image patch filtering.
- `dataset.py` — `RashidSequenceDataset`, temporal window builder, vectorized LUT encoding, irregular time features, optional dihedral augmentation, class weight helper.
- `datamodule.py` — `RashidDataConfig`, `create_rashid_datasets`, and `create_rashid_dataloaders`.
- `main.py` — teammate quickstart, summary CLI, and `TimeConditionedCRNNStarter` smoke test.

Run the test suite with:

```powershell
uv run pytest
```
## Training Configuration

The final model was trained using the following configuration:

| Parameter | Value |
| :--- | :--- |
| Model Architecture | TimeConditionedCRNNStarter |
| Number of Classes | 5 |
| Input Channels | 5 |
| Sequence Length | 6 |
| Prediction Horizon | 1 |
| Patch Size | 256 |
| Batch Size | 2 |
| Number of Workers | 0 |
| Hidden Channels | 32 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Loss Function | Weighted Cross Entropy |
| Class Weight Strategy | sqrt_inverse |

Class weights were calculated using the training dataset to address class imbalance.

## Final Test Results

The model was evaluated on the full test dataset using `test_loader`.
A confusion matrix was accumulated across all test batches and used to calculate
accuracy, Intersection over Union (IoU), precision, recall, F1-score, and specificity.

### Overall Performance

| Metric | Value |
| :--- | ---: |
| Accuracy | 95.07% |
| Macro Precision | 79.40% |
| Macro Recall | 75.86% |
| Macro F1-score | 74.97% |
| Weighted Precision | 95.13% |
| Weighted Recall | 95.07% |
| Weighted F1-score | 95.06% |
| Balanced Accuracy | 75.86% |
| Mean IoU | 70.45% |

### Class-wise Performance

| Class | Precision (%) | Recall (%) | F1-score (%) | IoU (%) | Specificity (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Water | 88.97 | 97.11 | 92.86 | 86.68 | 98.87 |
| Vegetation | 97.72 | 95.99 | 96.85 | 93.89 | 94.90 |
| Built | 87.42 | 90.32 | 88.85 | 79.93 | 97.53 |
| Bare | 95.48 | 95.47 | 95.47 | 91.34 | 99.72 |
| Snow and Ice | 27.40 | 0.42 | 0.84 | 0.42 | 100.00 |

### Results Analysis

The model achieved 95.07% overall accuracy and 70.45% Mean IoU.

Vegetation achieved the highest IoU (93.89%), followed by Bare (91.34%),
Water (86.68%), and Built (79.93%).

Snow and Ice showed very low recall (0.42%) and IoU (0.42%), indicating
difficulty identifying this minority class. This is consistent with its
very small support compared with the other land-cover classes.

### Evaluation Outputs

The evaluation process generated the following CSV files:

- `final_test_results.csv`
- `classification_metrics.csv`
- `overall_metrics.csv`

These files contain the final test metrics and class-wise evaluation results.