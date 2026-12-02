"""Spatial ROI mask discovery and patch tiling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .constants import RAW_NODATA_VALUE
from .metadata import RasterFrame


@dataclass(frozen=True, slots=True)
class PatchBox:
    """Spatial bounding box ``[y0:y1, x0:x1]`` inside the full raster grid."""

    y0: int
    x0: int
    y1: int
    x1: int
    roi_fraction: float

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def normalize_hw_pair(value: int | tuple[int, int], *, name: str) -> tuple[int, int]:
    """Normalize an integer or ``(h, w)`` tuple into positive ``(h, w)`` ints."""
    if isinstance(value, int):
        h, w = value, value
    elif isinstance(value, tuple) and len(value) == 2:
        h, w = int(value[0]), int(value[1])
    else:
        raise ValueError(f"{name} must be an int or (height, width) tuple, got {value!r}.")

    if h <= 0 or w <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {(h, w)}.")
    return h, w


def read_frame_array(path: str | Path) -> np.ndarray:
    """Load a single-band GeoTIFF raster as a 2D ``uint8`` NumPy array."""
    with Image.open(path) as img:
        arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D single-band raster in '{path}', got shape {arr.shape}."
        )
    return arr


def compute_roi_footprint(
    frames: Sequence[RasterFrame],
    *,
    nodata_value: int = RAW_NODATA_VALUE,
    sample_count: int = 5,
) -> np.ndarray:
    """Compute a 2D boolean mask of pixels inside the Region of Interest.

    Uses the intersection of valid pixels across up to ``sample_count`` evenly
    spaced frames (or all frames if ``sample_count <= 0`` or ``len(frames) <= sample_count``).
    Taking the intersection guards against rare single-frame masked pixels
    when selecting valid training patches.
    """
    if not frames:
        raise ValueError("Cannot compute ROI footprint from an empty frame sequence.")

    if sample_count <= 0 or len(frames) <= sample_count:
        indices = list(range(len(frames)))
    else:
        indices = sorted(
            {
                int(round(i * (len(frames) - 1) / (sample_count - 1)))
                for i in range(sample_count)
            }
        )

    roi_mask: np.ndarray | None = None
    for idx in indices:
        arr = read_frame_array(frames[idx].path)
        valid = arr != nodata_value
        roi_mask = valid if roi_mask is None else np.logical_and(roi_mask, valid)

    assert roi_mask is not None
    return roi_mask


def _axis_starts(length: int, window: int, stride: int, *, cover_edges: bool) -> list[int]:
    if window > length:
        raise ValueError(
            f"Patch dimension {window} exceeds raster dimension {length}."
        )
    starts = list(range(0, length - window + 1, stride))
    if cover_edges and starts[-1] != length - window:
        starts.append(length - window)
    return starts


def build_roi_patches(
    roi_mask: np.ndarray,
    *,
    patch_size: int | tuple[int, int] = 256,
    stride: int | tuple[int, int] | None = None,
    min_roi_fraction: float = 0.05,
    cover_edges: bool = True,
) -> tuple[PatchBox, ...]:
    """Generate spatial ``PatchBox`` tiles filtered by ROI pixel coverage.

    Args:
        roi_mask: 2D boolean array where ``True`` marks pixels inside the ROI.
        patch_size: Spatial patch size ``H`` or ``(H, W)``.
        stride: Step size between patches; defaults to ``patch_size``.
        min_roi_fraction: Minimum fraction of valid ROI pixels in ``[0.0, 1.0]``
            required to retain a patch. Patches with ``0.0`` valid pixels are
            always dropped when ``min_roi_fraction > 0``.
        cover_edges: If ``True``, include a final clamped tile at the bottom/right
            edge when the raster size is not evenly divisible by ``stride``.
    """
    if roi_mask.ndim != 2:
        raise ValueError(f"roi_mask must be 2D, got shape {roi_mask.shape}.")
    if not (0.0 <= min_roi_fraction <= 1.0):
        raise ValueError(
            f"min_roi_fraction must be within [0.0, 1.0], got {min_roi_fraction}."
        )

    patch_h, patch_w = normalize_hw_pair(patch_size, name="patch_size")
    stride_h, stride_w = normalize_hw_pair(
        patch_size if stride is None else stride,
        name="stride",
    )

    height, width = roi_mask.shape
    y_starts = _axis_starts(height, patch_h, stride_h, cover_edges=cover_edges)
    x_starts = _axis_starts(width, patch_w, stride_w, cover_edges=cover_edges)

    # Integral image (summed-area table) lets us evaluate ROI coverage in O(1) per tile.
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(roi_mask.astype(np.int64), axis=0), axis=1)
    patch_area = float(patch_h * patch_w)

    patches: list[PatchBox] = []
    for y0 in y_starts:
        y1 = y0 + patch_h
        for x0 in x_starts:
            x1 = x0 + patch_w
            valid_count = (
                integral[y1, x1]
                - integral[y0, x1]
                - integral[y1, x0]
                + integral[y0, x0]
            )
            roi_fraction = float(valid_count) / patch_area
            if roi_fraction >= min_roi_fraction:
                patches.append(
                    PatchBox(y0=y0, x0=x0, y1=y1, x1=x1, roi_fraction=roi_fraction)
                )

    if not patches:
        raise ValueError(
            "No spatial patches satisfied min_roi_fraction="
            f"{min_roi_fraction} for patch_size={(patch_h, patch_w)}."
        )
    return tuple(patches)
