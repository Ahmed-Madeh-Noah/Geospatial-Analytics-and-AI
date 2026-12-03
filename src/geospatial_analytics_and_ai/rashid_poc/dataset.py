"""PyTorch Dataset for irregular-interval Rashid LULC spatiotemporal sequences."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    DAYS_PER_YEAR,
    DEFAULT_TIME_SCALE_DAYS,
    NUM_CLASSES,
    RAW_NODATA_VALUE,
    RAW_TO_TARGET_LUT,
    SECONDS_PER_DAY,
)
from .metadata import RasterFrame
from .tiling import PatchBox, build_roi_patches, compute_roi_footprint, read_frame_array


@dataclass(frozen=True, slots=True)
class TemporalWindow:
    """A causal sequence of historical input frames paired with future target frames."""

    input_indices: tuple[int, ...]
    target_indices: tuple[int, ...]
    input_dt_days: tuple[float, ...]
    target_dt_days: tuple[float, ...]


def build_temporal_windows(
    all_frames: Sequence[RasterFrame],
    *,
    split_start: int,
    split_end: int,
    seq_len: int = 6,
    pred_horizon: int = 1,
    window_stride: int = 1,
    allow_prior_context: bool = True,
    max_target_gap_days: float | None = None,
) -> tuple[TemporalWindow, ...]:
    """Build causal sliding windows whose targets lie strictly inside ``[split_start, split_end)``.

    Args:
        all_frames: Chronologically ordered frames across the full timeline.
        split_start: Inclusive start index of the split's target range.
        split_end: Exclusive end index of the split's target range.
        seq_len: Number of historical input frames per sample.
        pred_horizon: Number of future target frames per sample.
        window_stride: Step size between successive target starting indices.
        allow_prior_context: If ``True``, validation/test targets near ``split_start``
            may draw historical inputs from earlier indices ``< split_start``.
            If ``False``, both inputs and targets stay within ``[split_start, split_end)``.
        max_target_gap_days: Optional upper bound on elapsed days between the last
            input frame and the first target frame.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
    if pred_horizon < 1:
        raise ValueError(f"pred_horizon must be >= 1, got {pred_horizon}.")
    if window_stride < 1:
        raise ValueError(f"window_stride must be >= 1, got {window_stride}.")
    if not (0 <= split_start < split_end <= len(all_frames)):
        raise ValueError(
            f"Invalid split range [{split_start}, {split_end}) for {len(all_frames)} frames."
        )
    if max_target_gap_days is not None and max_target_gap_days <= 0:
        raise ValueError(
            f"max_target_gap_days must be positive when set, got {max_target_gap_days}."
        )

    min_target_start = (
        max(split_start, seq_len) if allow_prior_context else split_start + seq_len
    )
    max_target_start_exclusive = split_end - pred_horizon + 1

    windows: list[TemporalWindow] = []
    for target_start in range(min_target_start, max_target_start_exclusive, window_stride):
        in_indices = tuple(range(target_start - seq_len, target_start))
        tgt_indices = tuple(range(target_start, target_start + pred_horizon))

        in_times = [all_frames[i].acquisition_time for i in in_indices]
        tgt_times = [all_frames[i].acquisition_time for i in tgt_indices]

        last_in_time = in_times[-1]
        first_target_gap = (
            tgt_times[0] - last_in_time
        ).total_seconds() / SECONDS_PER_DAY
        if max_target_gap_days is not None and first_target_gap > max_target_gap_days:
            continue

        in_dt = (0.0,) + tuple(
            (in_times[k] - in_times[k - 1]).total_seconds() / SECONDS_PER_DAY
            for k in range(1, seq_len)
        )
        tgt_dt = tuple(
            (t - last_in_time).total_seconds() / SECONDS_PER_DAY for t in tgt_times
        )
        windows.append(
            TemporalWindow(
                input_indices=in_indices,
                target_indices=tgt_indices,
                input_dt_days=in_dt,
                target_dt_days=tgt_dt,
            )
        )

    if not windows:
        raise ValueError(
            f"No valid temporal windows in range [{split_start}, {split_end}) "
            f"with seq_len={seq_len}, pred_horizon={pred_horizon}, "
            f"allow_prior_context={allow_prior_context}."
        )
    return tuple(windows)


def encode_time_features(
    timestamps: Sequence[datetime],
    dt_days: Sequence[float],
    *,
    time_scale_days: float = DEFAULT_TIME_SCALE_DAYS,
) -> np.ndarray:
    """Encode irregular timestamps into ``(len, 4)`` float32 features.

    Columns per step:
        0: ``dt_days / time_scale_days`` (linear elapsed time)
        1: ``log1p(dt_days) / log1p(time_scale_days)`` (compressed elapsed time)
        2: ``sin(2 * pi * day_of_year / 365.25)`` (seasonal phase)
        3: ``cos(2 * pi * day_of_year / 365.25)`` (seasonal phase)
    """
    if time_scale_days <= 0:
        raise ValueError(f"time_scale_days must be positive, got {time_scale_days}.")

    log_scale = math.log1p(time_scale_days)
    feats = np.empty((len(timestamps), 4), dtype=np.float32)

    for idx, (dt, delta) in enumerate(zip(timestamps, dt_days, strict=True)):
        clamped_delta = max(0.0, float(delta))
        year_start = datetime(dt.year, 1, 1, tzinfo=timezone.utc)
        doy = (dt - year_start).total_seconds() / SECONDS_PER_DAY
        phase = 2.0 * math.pi * (doy / DAYS_PER_YEAR)
        feats[idx, 0] = clamped_delta / time_scale_days
        feats[idx, 1] = math.log1p(clamped_delta) / log_scale
        feats[idx, 2] = math.sin(phase)
        feats[idx, 3] = math.cos(phase)
    return feats


def _build_input_lut(include_roi_channel: bool) -> np.ndarray:
    channels = NUM_CLASSES + (1 if include_roi_channel else 0)
    lut = np.zeros((NUM_CLASSES + 1, channels), dtype=np.float32)
    for class_val in range(1, NUM_CLASSES + 1):
        lut[class_val, class_val - 1] = 1.0
        if include_roi_channel:
            lut[class_val, NUM_CLASSES] = 1.0
    return lut


class RashidSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset yielding ROI-filtered spatiotemporal LULC patch sequences.

    Each sample is a dictionary containing:
        - ``inputs``: ``float32`` tensor of shape ``(T, C, H, W)`` where ``C=5``
          (one-hot Water, Vegetation, Built, Bare, Snow and Ice; out-of-ROI ``0``
          encoded as all zeros) or ``C=6`` when ``include_roi_channel=True``.
        - ``input_roi_mask``: ``bool`` tensor of shape ``(T, H, W)``.
        - ``targets``: ``int64`` tensor of shape ``(H, W)`` when ``pred_horizon == 1``
          and ``squeeze_single_horizon=True`` (otherwise ``(pred_horizon, H, W)``),
          with valid classes remapped ``1..5 -> 0..4`` and out-of-ROI ``0 -> -100``.
        - ``target_roi_mask``: ``bool`` tensor matching ``targets`` spatial/horizon shape.
        - ``input_dt_days``: ``float32`` tensor ``(T,)`` of inter-frame gaps in days.
        - ``target_dt_days``: ``float32`` tensor ``()`` or ``(pred_horizon,)`` of lead
          days from the last input frame to each target frame.
        - ``input_time_features``: ``float32`` tensor ``(T, 4)``.
        - ``target_time_features``: ``float32`` tensor ``(4,)`` or ``(pred_horizon, 4)``.
        - ``input_timestamps``: ``int64`` Unix epoch seconds ``(T,)``.
        - ``target_timestamps``: ``int64`` Unix epoch seconds ``()`` or ``(pred_horizon,)``.
        - ``patch_bbox``: ``int64`` tensor ``[y0, x0, y1, x1]`` in full-raster coords.
    """

    def __init__(
        self,
        all_frames: Sequence[RasterFrame],
        *,
        split_start: int | None = None,
        split_end: int | None = None,
        seq_len: int = 6,
        pred_horizon: int = 1,
        window_stride: int = 1,
        allow_prior_context: bool = True,
        max_target_gap_days: float | None = None,
        patch_size: int | tuple[int, int] = 256,
        patch_stride: int | tuple[int, int] | None = None,
        min_roi_fraction: float = 0.05,
        cover_edges: bool = True,
        roi_mask: np.ndarray | None = None,
        patches: Sequence[PatchBox] | None = None,
        include_roi_channel: bool = False,
        squeeze_single_horizon: bool = True,
        time_scale_days: float = DEFAULT_TIME_SCALE_DAYS,
        augment: bool = False,
        cache_size: int = 64,
        preload: bool = False,
    ) -> None:
        super().__init__()
        if not all_frames:
            raise ValueError("all_frames must not be empty.")
        if cache_size < 0:
            raise ValueError(f"cache_size must be >= 0, got {cache_size}.")

        self.all_frames = tuple(all_frames)
        self.split_start = 0 if split_start is None else split_start
        self.split_end = len(self.all_frames) if split_end is None else split_end
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        self.include_roi_channel = include_roi_channel
        self.squeeze_single_horizon = squeeze_single_horizon
        self.time_scale_days = time_scale_days
        self.augment = augment
        self.cache_size = cache_size
        self.preload = preload

        self.windows = build_temporal_windows(
            self.all_frames,
            split_start=self.split_start,
            split_end=self.split_end,
            seq_len=seq_len,
            pred_horizon=pred_horizon,
            window_stride=window_stride,
            allow_prior_context=allow_prior_context,
            max_target_gap_days=max_target_gap_days,
        )

        if patches is not None:
            if not patches:
                raise ValueError("Provided patches sequence must not be empty.")
            self.patches = tuple(patches)
            self.roi_mask = roi_mask
        else:
            if roi_mask is None:
                referenced = self._unique_frame_indices()
                sample_frames = [self.all_frames[i] for i in referenced]
                roi_mask = compute_roi_footprint(sample_frames)
            self.roi_mask = roi_mask
            self.patches = build_roi_patches(
                roi_mask,
                patch_size=patch_size,
                stride=patch_stride,
                min_roi_fraction=min_roi_fraction,
                cover_edges=cover_edges,
            )

        self._input_lut = _build_input_lut(include_roi_channel)
        self._target_lut = np.asarray(RAW_TO_TARGET_LUT, dtype=np.int64)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

        # Precompute temporal metadata per window so __getitem__ only slices rasters.
        self._window_time_cache = [
            self._precompute_window_timing(w) for w in self.windows
        ]

        if preload:
            self._preload_referenced_frames()

    def _unique_frame_indices(self) -> list[int]:
        indices: set[int] = set()
        for window in self.windows:
            indices.update(window.input_indices)
            indices.update(window.target_indices)
        return sorted(indices)

    def _unique_target_indices(self) -> list[int]:
        indices: set[int] = set()
        for window in self.windows:
            indices.update(window.target_indices)
        return sorted(indices)

    def _precompute_window_timing(
        self, window: TemporalWindow
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        in_frames = [self.all_frames[i] for i in window.input_indices]
        tgt_frames = [self.all_frames[i] for i in window.target_indices]

        in_dt = np.asarray(window.input_dt_days, dtype=np.float32)
        tgt_dt = np.asarray(window.target_dt_days, dtype=np.float32)

        in_feats = encode_time_features(
            [f.acquisition_time for f in in_frames],
            window.input_dt_days,
            time_scale_days=self.time_scale_days,
        )
        tgt_feats = encode_time_features(
            [f.acquisition_time for f in tgt_frames],
            window.target_dt_days,
            time_scale_days=self.time_scale_days,
        )
        in_ts = np.asarray([f.timestamp_seconds for f in in_frames], dtype=np.int64)
        tgt_ts = np.asarray([f.timestamp_seconds for f in tgt_frames], dtype=np.int64)
        return in_dt, tgt_dt, in_feats, tgt_feats, in_ts, tgt_ts

    def _preload_referenced_frames(self) -> None:
        for idx in self._unique_frame_indices():
            self._cache[idx] = self._load_validated_frame(idx)

    def _load_validated_frame(self, frame_idx: int) -> np.ndarray:
        arr = read_frame_array(self.all_frames[frame_idx].path)
        if arr.max(initial=0) > NUM_CLASSES:
            raise ValueError(
                f"Frame '{self.all_frames[frame_idx].path.name}' contains unexpected "
                f"label value {int(arr.max())} > {NUM_CLASSES}."
            )
        return arr

    def _get_frame(self, frame_idx: int) -> np.ndarray:
        cached = self._cache.get(frame_idx)
        if cached is not None:
            if not self.preload and self.cache_size > 0:
                self._cache.move_to_end(frame_idx)
            return cached

        arr = self._load_validated_frame(frame_idx)
        if self.preload or self.cache_size > 0:
            self._cache[frame_idx] = arr
            if not self.preload and len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return arr

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        if not self.preload:
            # Avoid pickling decoded frame arrays across Windows DataLoader worker spawns.
            state["_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self.windows) * len(self.patches)

    def _extract_patch_stack(
        self, frame_indices: tuple[int, ...], patch: PatchBox
    ) -> np.ndarray:
        stack = np.empty(
            (len(frame_indices), patch.height, patch.width), dtype=np.uint8
        )
        for t, frame_idx in enumerate(frame_indices):
            frame = self._get_frame(frame_idx)
            stack[t] = frame[patch.y0 : patch.y1, patch.x0 : patch.x1]
        return stack

    @staticmethod
    def _apply_dihedral_augment(
        in_stack: np.ndarray, tgt_stack: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        square = in_stack.shape[1] == in_stack.shape[2]
        k_choices = 4 if square else 2
        k = int(torch.randint(0, k_choices, (1,)).item())
        if not square:
            k *= 2
        if k > 0:
            in_stack = np.rot90(in_stack, k=k, axes=(1, 2))
            tgt_stack = np.rot90(tgt_stack, k=k, axes=(1, 2))
        if bool(torch.randint(0, 2, (1,)).item()):
            in_stack = np.flip(in_stack, axis=2)
            tgt_stack = np.flip(tgt_stack, axis=2)
        if bool(torch.randint(0, 2, (1,)).item()):
            in_stack = np.flip(in_stack, axis=1)
            tgt_stack = np.flip(tgt_stack, axis=1)
        return in_stack, tgt_stack

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Index {index} out of range for dataset size {len(self)}.")

        num_patches = len(self.patches)
        window_idx, patch_idx = divmod(index, num_patches)
        window = self.windows[window_idx]
        patch = self.patches[patch_idx]

        in_patches = self._extract_patch_stack(window.input_indices, patch)
        tgt_patches = self._extract_patch_stack(window.target_indices, patch)

        if self.augment:
            in_patches, tgt_patches = self._apply_dihedral_augment(
                in_patches, tgt_patches
            )

        encoded_inputs = np.ascontiguousarray(
            self._input_lut[in_patches].transpose(0, 3, 1, 2)
        )
        encoded_targets = np.ascontiguousarray(self._target_lut[tgt_patches])
        in_mask = np.ascontiguousarray(in_patches != RAW_NODATA_VALUE)
        tgt_mask = np.ascontiguousarray(tgt_patches != RAW_NODATA_VALUE)

        in_dt, tgt_dt, in_feats, tgt_feats, in_ts, tgt_ts = self._window_time_cache[
            window_idx
        ]

        targets_t = torch.from_numpy(encoded_targets)
        tgt_mask_t = torch.from_numpy(tgt_mask)
        tgt_dt_t = torch.from_numpy(tgt_dt.copy())
        tgt_feats_t = torch.from_numpy(tgt_feats.copy())
        tgt_ts_t = torch.from_numpy(tgt_ts.copy())

        if self.squeeze_single_horizon and self.pred_horizon == 1:
            targets_t = targets_t.squeeze(0)
            tgt_mask_t = tgt_mask_t.squeeze(0)
            tgt_dt_t = tgt_dt_t.squeeze(0)
            tgt_feats_t = tgt_feats_t.squeeze(0)
            tgt_ts_t = tgt_ts_t.squeeze(0)

        return {
            "inputs": torch.from_numpy(encoded_inputs),
            "input_roi_mask": torch.from_numpy(in_mask),
            "targets": targets_t,
            "target_roi_mask": tgt_mask_t,
            "input_dt_days": torch.from_numpy(in_dt.copy()),
            "target_dt_days": tgt_dt_t,
            "input_time_features": torch.from_numpy(in_feats.copy()),
            "target_time_features": tgt_feats_t,
            "input_timestamps": torch.from_numpy(in_ts.copy()),
            "target_timestamps": tgt_ts_t,
            "patch_bbox": torch.tensor(
                [patch.y0, patch.x0, patch.y1, patch.x1], dtype=torch.int64
            ),
        }

    def compute_class_counts(self) -> torch.Tensor:
        """Count valid pixels per class ``0..4`` across unique target frames.

        Excludes raw ``0`` (outside ROI / NoData).
        """
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        for frame_idx in self._unique_target_indices():
            arr = self._get_frame(frame_idx)
            bc = np.bincount(arr.ravel(), minlength=NUM_CLASSES + 1)
            counts += bc[1 : NUM_CLASSES + 1]
        return torch.from_numpy(counts)

    def compute_class_weights(
        self,
        *,
        strategy: Literal["inverse", "sqrt_inverse", "median_frequency"] = "sqrt_inverse",
        max_weight: float | None = 10.0,
    ) -> torch.Tensor:
        """Compute normalized ``float32`` loss weights for classes ``0..4``.

        Args:
            strategy:
                - ``"inverse"``: ``total / count``
                - ``"sqrt_inverse"``: ``sqrt(total / count)`` (stabilized for rare classes)
                - ``"median_frequency"``: ``median_freq / freq``
            max_weight: Optional upper clamp before mean-normalization.
        """
        counts = self.compute_class_counts().to(dtype=torch.float64)
        positive = counts > 0
        if not bool(positive.any()):
            raise ValueError("All valid class counts are zero; cannot compute weights.")

        total = counts[positive].sum()
        freqs = torch.zeros_like(counts)
        freqs[positive] = counts[positive] / total

        weights = torch.zeros_like(counts)
        if strategy == "inverse":
            weights[positive] = 1.0 / freqs[positive]
        elif strategy == "sqrt_inverse":
            weights[positive] = torch.sqrt(1.0 / freqs[positive])
        elif strategy == "median_frequency":
            median_freq = freqs[positive].median()
            weights[positive] = median_freq / freqs[positive]
        else:
            raise ValueError(f"Unsupported class weight strategy: {strategy!r}.")

        if max_weight is not None:
            if max_weight <= 0:
                raise ValueError(f"max_weight must be positive, got {max_weight}.")
            weights[positive] = torch.clamp(weights[positive], max=max_weight)

        weights[positive] = weights[positive] / weights[positive].mean()
        return weights.to(dtype=torch.float32)
