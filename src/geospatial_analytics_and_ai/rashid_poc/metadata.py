"""Filename timestamp parsing, frame discovery, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Sequence

from PIL import Image

from .constants import SECONDS_PER_DAY

_TIMESTAMP_PATTERN = re.compile(r"^\d{8}T\d{6}$")
_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S"


@dataclass(frozen=True, slots=True)
class RasterFrame:
    """Metadata describing a single chronological GeoTIFF LULC observation."""

    path: Path
    acquisition_time: datetime
    product_time: datetime | None
    tile_id: str | None
    height: int
    width: int

    @property
    def timestamp_seconds(self) -> int:
        """UTC Unix timestamp in whole seconds."""
        return int(self.acquisition_time.timestamp())


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Chronologically partitioned frame sequences with optional boundary context."""

    train: tuple[RasterFrame, ...]
    val: tuple[RasterFrame, ...]
    test: tuple[RasterFrame, ...]
    val_start_index: int
    test_start_index: int
    all_frames: tuple[RasterFrame, ...]


def parse_frame_filename(path: Path) -> tuple[datetime, datetime | None, str | None]:
    """Parse acquisition timestamp, optional product timestamp, and tile ID from filename.

    Expected naming pattern: ``YYYYMMDDTHHMMSS_YYYYMMDDTHHMMSS_TILE.tif``,
    such as ``20150816T084006_20150816T084929_T36RTV.tif``.
    Also accepts ``YYYYMMDDTHHMMSS[_TILE].tif`` when only one timestamp is present.
    """
    parts = path.stem.split("_")
    if not parts or not _TIMESTAMP_PATTERN.match(parts[0]):
        raise ValueError(
            f"Filename '{path.name}' does not start with a valid "
            "'YYYYMMDDTHHMMSS' acquisition timestamp."
        )

    acquisition_time = datetime.strptime(parts[0], _TIMESTAMP_FORMAT).replace(
        tzinfo=timezone.utc
    )

    product_time: datetime | None = None
    remaining_idx = 1
    if len(parts) > 1 and _TIMESTAMP_PATTERN.match(parts[1]):
        product_time = datetime.strptime(parts[1], _TIMESTAMP_FORMAT).replace(
            tzinfo=timezone.utc
        )
        remaining_idx = 2

    tile_parts = [part for part in parts[remaining_idx:] if part]
    tile_id = "_".join(tile_parts) if tile_parts else None
    return acquisition_time, product_time, tile_id


def discover_frames(
    data_dir: str | Path,
    *,
    pattern: str = "*.tif",
    verify_uniform_shape: bool = True,
) -> tuple[RasterFrame, ...]:
    """Discover and chronologically sort GeoTIFF frames in ``data_dir``.

    Reads only image headers via Pillow so discovery stays lightweight.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Data path is not a directory: {root}")

    paths = sorted(p for p in root.glob(pattern) if p.is_file())
    if not paths:
        raise FileNotFoundError(
            f"No files matching '{pattern}' found in directory: {root}"
        )

    frames: list[RasterFrame] = []
    expected_shape: tuple[int, int] | None = None

    for path in paths:
        acq_time, prod_time, tile_id = parse_frame_filename(path)
        with Image.open(path) as img:
            width, height = img.size
        if verify_uniform_shape:
            if expected_shape is None:
                expected_shape = (height, width)
            elif (height, width) != expected_shape:
                raise ValueError(
                    f"Frame '{path.name}' has shape {(height, width)}, "
                    f"expected uniform shape {expected_shape}."
                )
        frames.append(
            RasterFrame(
                path=path.resolve(),
                acquisition_time=acq_time,
                product_time=prod_time,
                tile_id=tile_id,
                height=height,
                width=width,
            )
        )

    frames.sort(key=lambda frame: (frame.acquisition_time, frame.path.name))
    return tuple(frames)


def compute_interval_days(frames: Sequence[RasterFrame]) -> list[float]:
    """Return elapsed days between consecutive sorted frames."""
    if len(frames) < 2:
        return []
    return [
        (frames[i + 1].acquisition_time - frames[i].acquisition_time).total_seconds()
        / SECONDS_PER_DAY
        for i in range(len(frames) - 1)
    ]


def summarize_intervals(frames: Sequence[RasterFrame]) -> dict[str, float | int]:
    """Compute summary statistics (count, span, min/median/mean/max gaps in days)."""
    if not frames:
        raise ValueError("Cannot summarize intervals of an empty frame sequence.")
    intervals = compute_interval_days(frames)
    if not intervals:
        return {
            "num_frames": len(frames),
            "total_span_days": 0.0,
            "min_gap_days": 0.0,
            "median_gap_days": 0.0,
            "mean_gap_days": 0.0,
            "max_gap_days": 0.0,
        }

    sorted_gaps = sorted(intervals)
    mid = len(sorted_gaps) // 2
    if len(sorted_gaps) % 2 == 1:
        median_gap = sorted_gaps[mid]
    else:
        median_gap = 0.5 * (sorted_gaps[mid - 1] + sorted_gaps[mid])

    total_span = (
        frames[-1].acquisition_time - frames[0].acquisition_time
    ).total_seconds() / SECONDS_PER_DAY
    return {
        "num_frames": len(frames),
        "total_span_days": total_span,
        "min_gap_days": sorted_gaps[0],
        "median_gap_days": median_gap,
        "mean_gap_days": sum(intervals) / len(intervals),
        "max_gap_days": sorted_gaps[-1],
    }


def split_frames_chronologically(
    frames: Sequence[RasterFrame],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> TemporalSplit:
    """Split sorted frames chronologically into non-overlapping train/val/test segments."""
    if not frames:
        raise ValueError("Cannot split an empty sequence of frames.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must all be positive.")
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.6f}."
        )

    n = len(frames)
    if n < 3:
        raise ValueError(
            f"Need at least 3 frames for train/val/test split, got {n}."
        )

    ordered = tuple(sorted(frames, key=lambda f: (f.acquisition_time, f.path.name)))
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    val_start = n_train
    test_start = n_train + n_val
    return TemporalSplit(
        train=ordered[:val_start],
        val=ordered[val_start:test_start],
        test=ordered[test_start:],
        val_start_index=val_start,
        test_start_index=test_start,
        all_frames=ordered,
    )
