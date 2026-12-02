"""Configuration and DataLoader factory for the Rashid PoC CRNN dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .constants import DEFAULT_DATA_DIR, DEFAULT_TIME_SCALE_DAYS
from .dataset import RashidSequenceDataset
from .metadata import (
    TemporalSplit,
    discover_frames,
    split_frames_chronologically,
    summarize_intervals,
)
from .tiling import build_roi_patches, compute_roi_footprint


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNG deterministically inside each DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@dataclass(frozen=True, slots=True)
class RashidDataConfig:
    """Configuration for Rashid PoC spatiotemporal LULC DataLoaders."""

    data_dir: str | Path = DEFAULT_DATA_DIR
    seq_len: int = 6
    pred_horizon: int = 1
    window_stride: int = 1
    allow_prior_context: bool = True
    max_target_gap_days: float | None = None
    patch_size: int | tuple[int, int] = 256
    train_patch_stride: int | tuple[int, int] | None = None
    eval_patch_stride: int | tuple[int, int] | None = None
    min_roi_fraction: float = 0.05
    cover_edges: bool = True
    include_roi_channel: bool = False
    squeeze_single_horizon: bool = True
    time_scale_days: float = DEFAULT_TIME_SCALE_DAYS
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    augment_train: bool = False
    batch_size: int = 8
    eval_batch_size: int | None = None
    num_workers: int = 0
    pin_memory: bool | None = None
    persistent_workers: bool | None = None
    drop_last_train: bool = False
    cache_size: int = 64
    preload: bool = False
    seed: int = 42


@dataclass(frozen=True, slots=True)
class RashidDatasets:
    """Container holding train/val/test Datasets along with split metadata."""

    train: RashidSequenceDataset
    val: RashidSequenceDataset
    test: RashidSequenceDataset
    split: TemporalSplit
    roi_mask: np.ndarray
    interval_summary: dict[str, float | int]


@dataclass(frozen=True, slots=True)
class RashidDataLoaders:
    """Container holding train/val/test PyTorch DataLoaders and underlying datasets."""

    train: DataLoader[dict[str, torch.Tensor]]
    val: DataLoader[dict[str, torch.Tensor]]
    test: DataLoader[dict[str, torch.Tensor]]
    datasets: RashidDatasets


def create_rashid_datasets(config: RashidDataConfig | None = None) -> RashidDatasets:
    """Discover GeoTIFFs, split chronologically, tile ROI, and build split datasets."""
    cfg = RashidDataConfig() if config is None else config
    frames = discover_frames(cfg.data_dir)
    interval_summary = summarize_intervals(frames)
    split = split_frames_chronologically(
        frames,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
    )

    roi_mask = compute_roi_footprint(split.train)
    train_patches = build_roi_patches(
        roi_mask,
        patch_size=cfg.patch_size,
        stride=cfg.train_patch_stride,
        min_roi_fraction=cfg.min_roi_fraction,
        cover_edges=cfg.cover_edges,
    )
    if cfg.eval_patch_stride == cfg.train_patch_stride:
        eval_patches = train_patches
    else:
        eval_patches = build_roi_patches(
            roi_mask,
            patch_size=cfg.patch_size,
            stride=cfg.eval_patch_stride,
            min_roi_fraction=cfg.min_roi_fraction,
            cover_edges=cfg.cover_edges,
        )

    common_kwargs = {
        "all_frames": split.all_frames,
        "seq_len": cfg.seq_len,
        "pred_horizon": cfg.pred_horizon,
        "window_stride": cfg.window_stride,
        "allow_prior_context": cfg.allow_prior_context,
        "max_target_gap_days": cfg.max_target_gap_days,
        "roi_mask": roi_mask,
        "include_roi_channel": cfg.include_roi_channel,
        "squeeze_single_horizon": cfg.squeeze_single_horizon,
        "time_scale_days": cfg.time_scale_days,
        "cache_size": cfg.cache_size,
        "preload": cfg.preload,
    }

    train_dataset = RashidSequenceDataset(
        split_start=0,
        split_end=split.val_start_index,
        patches=train_patches,
        augment=cfg.augment_train,
        **common_kwargs,
    )
    val_dataset = RashidSequenceDataset(
        split_start=split.val_start_index,
        split_end=split.test_start_index,
        patches=eval_patches,
        augment=False,
        **common_kwargs,
    )
    test_dataset = RashidSequenceDataset(
        split_start=split.test_start_index,
        split_end=len(split.all_frames),
        patches=eval_patches,
        augment=False,
        **common_kwargs,
    )

    return RashidDatasets(
        train=train_dataset,
        val=val_dataset,
        test=test_dataset,
        split=split,
        roi_mask=roi_mask,
        interval_summary=interval_summary,
    )


def create_rashid_dataloaders(
    config: RashidDataConfig | None = None,
) -> RashidDataLoaders:
    """Create train, validation, and test PyTorch DataLoaders for Rashid PoC."""
    cfg = RashidDataConfig() if config is None else config
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}.")
    eval_batch_size = cfg.batch_size if cfg.eval_batch_size is None else cfg.eval_batch_size
    if eval_batch_size < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_batch_size}.")
    if cfg.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {cfg.num_workers}.")

    datasets = create_rashid_datasets(cfg)
    pin_memory = torch.cuda.is_available() if cfg.pin_memory is None else cfg.pin_memory
    persistent_workers = (
        cfg.num_workers > 0 if cfg.persistent_workers is None else cfg.persistent_workers
    )
    if cfg.num_workers == 0:
        persistent_workers = False

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg.seed)

    worker_fn = seed_dataloader_worker if cfg.num_workers > 0 else None

    train_loader = DataLoader(
        datasets.train,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=cfg.drop_last_train,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=worker_fn,
        generator=train_generator,
    )
    val_loader = DataLoader(
        datasets.val,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=worker_fn,
    )
    test_loader = DataLoader(
        datasets.test,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=worker_fn,
    )

    return RashidDataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        datasets=datasets,
    )
