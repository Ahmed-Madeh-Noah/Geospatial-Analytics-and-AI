# Shibin Al Kum PoC

## 1. Overview

This Proof of Concept (PoC) explores spatiotemporal land-cover prediction for the Shibin Al Kum study area using a sequence-based deep learning model.

The notebook processes chronological GeoTIFF images, creates temporal sequences, trains a Spatiotemporal U-Net model, and evaluates its land-cover predictions.

## 2. Source Code

Source notebook:

`src/geospatial_analytics_and_ai/shibin_al_kum_poc/model.ipynb`

The notebook contains the complete workflow, including:

- Loading and inspecting GeoTIFF images.
- Extracting dates from image filenames.
- Sorting images chronologically.
- Splitting images into training and testing sets.
- Building temporal sequences.
- Defining and training the deep learning model.
- Evaluating predictions using classification metrics.
- Visualizing predicted and ground-truth land-cover maps.
- Exporting a predicted GeoTIFF.

## 3. Dataset and Temporal Split

The notebook uses GeoTIFF files as input.

Dates are extracted from the first eight characters of each filename using the `YYYYMMDD` format.

The temporal split implemented in the notebook is:

- Training: images with year less than or equal to 2024.
- Testing: images with year greater than 2024.

Images are sorted chronologically before sequence generation.

## 4. Dataset Preparation

A custom dataset class, `SpatiotemporalMaskDataset`, is used to generate temporal samples.

Configuration:

| Parameter | Value |
|---|---:|
| Sequence length | 4 |
| Batch size | 4 |
| DataLoader workers | 0 |
| Training shuffle | True |
| Testing shuffle | False |

Each sample uses four consecutive images as input and the following image as its target.

## 5. Model Architecture

The notebook implements a Spatiotemporal U-Net model using a ConvLSTM cell.

Main configuration:

| Parameter | Value |
|---|---:|
| Model | Spatiotemporal U-Net |
| Temporal component | ConvLSTM |
| Hidden dimension | 32 |
| Kernel size | 3 × 3 |
| Input channels | 1 |
| Number of output classes | 6 |

The model is designed to learn spatial and temporal patterns from the input image sequences.

## 6. Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 5 |
| Batch size | 4 |
| Execution device | CUDA |

### Training Results

| Epoch | Average Training Loss |
|---|---:|
| 1 | 0.6670 |
| 2 | 0.2533 |
| 3 | 0.2263 |
| 4 | 0.2054 |
| 5 | 0.1960 |

Training completed successfully, with the average training loss decreasing across the five epochs.

## 7. Land-Cover Classes

The model uses six output classes:

| Class ID | Class Name |
|---:|---|
| 0 | Nodata / Outside ROI |
| 1 | Water |
| 2 | Vegetation |
| 3 | Built-up / Urban |
| 4 | Bare Land / Desert |
| 5 | Snow & Ice |

## 8. Evaluation Results

The model was evaluated using a confusion matrix and the following metrics:

- Overall Accuracy (OA)
- Precision
- Recall
- F1-score
- Intersection over Union (IoU)

### Overall Accuracy

**93.76%**

### Per-Class Metrics

| Class | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|
| Nodata / Outside ROI | 0.9992 | 1.0000 | 0.9996 | 0.9991 |
| Water | 0.8649 | 0.6081 | 0.7141 | 0.5554 |
| Vegetation | 0.9413 | 0.9482 | 0.9447 | 0.8953 |
| Built-up / Urban | 0.8822 | 0.9071 | 0.8945 | 0.8092 |
| Bare Land / Desert | 0.6134 | 0.4815 | 0.5395 | 0.3694 |
| Snow & Ice | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Macro Average

| Metric | All Classes | Land Classes |
|---|---:|---:|
| Precision | 0.7168 | 0.6604 |
| Recall | 0.6575 | 0.5890 |
| F1-score | 0.6821 | 0.6186 |
| IoU | 0.6047 | 0.5258 |

## 9. Confusion Matrix

```text
[[23280046      815      299       10        0        0]
 [    2150   273987   150026    24392       10        0]
 [   16092      225 18540888   974071    21933        0]
 [     818    39003   873032 15008473  623716        0]
 [     106     2333   115235   985578  1024635        0]
 [      31      411    18213    19275      142        0]]