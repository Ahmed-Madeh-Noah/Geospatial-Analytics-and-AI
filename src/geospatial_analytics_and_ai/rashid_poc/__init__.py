"""PyTorch DataLoaders and preprocessing utilities for the Rashid PoC LULC dataset."""

from .constants import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    DEFAULT_TIME_SCALE_DAYS,
    NUM_CLASSES,
    RAW_CLASS_TO_NAME,
    RAW_NODATA_VALUE,
    RAW_TO_TARGET_LUT,
    TARGET_IGNORE_INDEX,
)
from .datamodule import (
    RashidDataConfig,
    RashidDataLoaders,
    RashidDatasets,
    create_rashid_dataloaders,
    create_rashid_datasets,
)
from .dataset import (
    RashidSequenceDataset,
    TemporalWindow,
    build_temporal_windows,
    encode_time_features,
)
from .metadata import (
    RasterFrame,
    TemporalSplit,
    compute_interval_days,
    discover_frames,
    parse_frame_filename,
    split_frames_chronologically,
    summarize_intervals,
)
from .tiling import (
    PatchBox,
    build_roi_patches,
    compute_roi_footprint,
    read_frame_array,
)

__all__ = [
    "CLASS_DESCRIPTIONS",
    "CLASS_NAMES",
    "DEFAULT_DATA_DIR",
    "DEFAULT_TIME_SCALE_DAYS",
    "NUM_CLASSES",
    "PatchBox",
    "RAW_CLASS_TO_NAME",
    "RAW_NODATA_VALUE",
    "RAW_TO_TARGET_LUT",
    "RasterFrame",
    "RashidDataConfig",
    "RashidDataLoaders",
    "RashidDatasets",
    "RashidSequenceDataset",
    "TARGET_IGNORE_INDEX",
    "TemporalSplit",
    "TemporalWindow",
    "build_roi_patches",
    "build_temporal_windows",
    "compute_interval_days",
    "compute_roi_footprint",
    "create_rashid_dataloaders",
    "create_rashid_datasets",
    "discover_frames",
    "encode_time_features",
    "parse_frame_filename",
    "read_frame_array",
    "split_frames_chronologically",
    "summarize_intervals",
]
