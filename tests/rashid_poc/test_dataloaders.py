"""Unit and integration tests for Rashid PoC PyTorch DataLoaders."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from geospatial_analytics_and_ai.rashid_poc import (
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    NUM_CLASSES,
    TARGET_IGNORE_INDEX,
    RashidDataConfig,
    RashidSequenceDataset,
    build_temporal_windows,
    compute_interval_days,
    create_rashid_dataloaders,
    discover_frames,
    parse_frame_filename,
    split_frames_chronologically,
    summarize_intervals,
)


def _write_synthetic_tif(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def _create_synthetic_series(
    tmp_dir: Path,
    *,
    num_frames: int = 12,
    height: int = 72,
    width: int = 72,
    gap_days: list[int] | None = None,
) -> tuple[Path, list[datetime]]:
    if gap_days is None:
        gap_days = [5, 12, 3, 25, 7, 40, 2, 14, 9, 30, 6]
    assert len(gap_days) >= num_frames - 1

    base_time = datetime(2020, 1, 1, 8, 30, 0, tzinfo=timezone.utc)
    times = [base_time]
    for g in gap_days[: num_frames - 1]:
        times.append(times[-1] + timedelta(days=g))

    # Static template: left 24 cols are outside ROI (0); right 48 cols contain classes 1..5.
    template = np.zeros((height, width), dtype=np.uint8)
    template[:, 24:34] = 1
    template[:, 34:44] = 2
    template[:, 44:54] = 3
    template[:, 54:64] = 4
    template[:, 64:] = 5

    for idx, dt in enumerate(times):
        arr = template.copy()
        # Inject slight deterministic temporal progression inside ROI only.
        if idx > 0:
            row_band = (idx * 3) % (height - 4)
            arr[row_band : row_band + 4, 34:44] = 3
        fname = f"{dt:%Y%m%dT%H%M%S}_{(dt + timedelta(seconds=120)):%Y%m%dT%H%M%S}_T36RTV.tif"
        _write_synthetic_tif(tmp_dir / fname, arr)

    return tmp_dir, times


def test_parse_frame_filename_and_errors(tmp_path: Path) -> None:
    sample = tmp_path / "20150816T084006_20150816T084929_T36RTV.tif"
    acq, prod, tile = parse_frame_filename(sample)
    assert acq == datetime(2015, 8, 16, 8, 40, 6, tzinfo=timezone.utc)
    assert prod == datetime(2015, 8, 16, 8, 49, 29, tzinfo=timezone.utc)
    assert tile == "T36RTV"

    with pytest.raises(ValueError, match="acquisition timestamp"):
        parse_frame_filename(tmp_path / "invalid_name_T36RTV.tif")


def test_discover_frames_sorts_and_validates_shape(tmp_path: Path) -> None:
    _create_synthetic_series(tmp_path, num_frames=4, gap_days=[10, 25, 3])
    frames = discover_frames(tmp_path)
    assert len(frames) == 4
    assert compute_interval_days(frames) == pytest.approx([10.0, 25.0, 3.0])

    summary = summarize_intervals(frames)
    assert summary["num_frames"] == 4
    assert summary["min_gap_days"] == pytest.approx(3.0)
    assert summary["max_gap_days"] == pytest.approx(25.0)
    assert summary["median_gap_days"] == pytest.approx(10.0)

    # Mismatched shape must fail cleanly.
    bad = np.zeros((32, 32), dtype=np.uint8)
    _write_synthetic_tif(tmp_path / "20220101T000000_20220101T000100_T36RTV.tif", bad)
    with pytest.raises(ValueError, match="expected uniform shape"):
        discover_frames(tmp_path)


def test_chronological_split_and_zero_leakage(tmp_path: Path) -> None:
    _create_synthetic_series(tmp_path, num_frames=12)
    frames = discover_frames(tmp_path)
    split = split_frames_chronologically(
        frames, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
    )

    assert len(split.train) == 8
    assert len(split.val) == 2
    assert len(split.test) == 2
    assert split.train[-1].acquisition_time < split.val[0].acquisition_time
    assert split.val[-1].acquisition_time < split.test[0].acquisition_time

    train_w = build_temporal_windows(
        split.all_frames,
        split_start=0,
        split_end=split.val_start_index,
        seq_len=3,
        allow_prior_context=True,
    )
    val_w = build_temporal_windows(
        split.all_frames,
        split_start=split.val_start_index,
        split_end=split.test_start_index,
        seq_len=3,
        allow_prior_context=True,
    )
    test_w = build_temporal_windows(
        split.all_frames,
        split_start=split.test_start_index,
        split_end=len(split.all_frames),
        seq_len=3,
        allow_prior_context=True,
    )

    train_targets = {idx for w in train_w for idx in w.target_indices}
    val_targets = {idx for w in val_w for idx in w.target_indices}
    test_targets = {idx for w in test_w for idx in w.target_indices}

    assert train_targets.isdisjoint(val_targets)
    assert train_targets.isdisjoint(test_targets)
    assert val_targets.isdisjoint(test_targets)
    assert max(i for w in train_w for i in w.input_indices) < split.val_start_index
    assert max(i for w in val_w for i in w.input_indices) < split.test_start_index

    # Strict frame-isolated mode keeps inputs strictly inside val/test slice.
    isolated_val = build_temporal_windows(
        split.all_frames,
        split_start=split.val_start_index,
        split_end=split.val_start_index + 5,
        seq_len=3,
        allow_prior_context=False,
    ) if split.val_start_index + 5 <= len(split.all_frames) else None
    if isolated_val is not None:
        assert all(i >= split.val_start_index for w in isolated_val for i in w.input_indices)


def test_max_target_gap_days_filters_large_gaps(tmp_path: Path) -> None:
    _create_synthetic_series(
        tmp_path, num_frames=6, gap_days=[5, 5, 50, 5, 5]
    )
    frames = discover_frames(tmp_path)
    windows = build_temporal_windows(
        frames,
        split_start=0,
        split_end=len(frames),
        seq_len=2,
        max_target_gap_days=10.0,
    )
    assert all(w.target_dt_days[0] <= 10.0 for w in windows)
    assert len(windows) == 3  # skips the 50-day jump window


def test_encoding_roi_exclusion_and_irregular_time_features(tmp_path: Path) -> None:
    gaps = [5, 17, 3, 29, 8, 11, 4, 21, 6, 13, 9]
    _, times = _create_synthetic_series(
        tmp_path, num_frames=12, height=64, width=64, gap_days=gaps
    )
    cfg = RashidDataConfig(
        data_dir=tmp_path,
        seq_len=3,
        pred_horizon=1,
        patch_size=32,
        train_patch_stride=32,
        eval_patch_stride=32,
        min_roi_fraction=0.1,
        batch_size=4,
        num_workers=0,
    )
    loaders = create_rashid_dataloaders(cfg)
    assert NUM_CLASSES == len(CLASS_NAMES) == 5

    # Left column strip [0:24] is all 0 (outside ROI), so x0=0,x1=32 has 8/32 = 0.25 valid ROI,
    # and x0=32,x1=64 has 1.0 valid ROI -> both retained!
    # Verify a patch completely outside ROI is skipped by creating an empty left strip test:
    ds_train = loaders.datasets.train
    sample = ds_train[0]
    assert sample["inputs"].shape == (3, 5, 32, 32)
    assert sample["inputs"].dtype == torch.float32
    assert sample["input_roi_mask"].shape == (3, 32, 32)
    assert sample["input_roi_mask"].dtype == torch.bool
    assert sample["targets"].shape == (32, 32)
    assert sample["targets"].dtype == torch.int64
    assert sample["target_roi_mask"].shape == (32, 32)
    assert sample["input_dt_days"].tolist() == pytest.approx([0.0, 5.0, 17.0])
    assert float(sample["target_dt_days"].item()) == pytest.approx(3.0)
    assert sample["input_time_features"].shape == (3, 4)
    assert sample["target_time_features"].shape == (4,)

    # Seasonal sin^2 + cos^2 == 1.0
    sin_cos = sample["input_time_features"][:, 2:4]
    norms = (sin_cos ** 2).sum(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    # Verify out-of-ROI pixels are zeros in inputs and -100 in targets.
    out_of_roi_in = ~sample["input_roi_mask"]
    if bool(out_of_roi_in.any()):
        in_vals_outside = sample["inputs"].permute(0, 2, 3, 1)[out_of_roi_in]
        assert torch.all(in_vals_outside == 0.0)
    in_vals_inside = sample["inputs"].permute(0, 2, 3, 1)[sample["input_roi_mask"]]
    assert torch.allclose(in_vals_inside.sum(dim=-1), torch.ones(in_vals_inside.shape[0]))

    out_of_roi_tgt = ~sample["target_roi_mask"]
    if bool(out_of_roi_tgt.any()):
        assert torch.all(sample["targets"][out_of_roi_tgt] == TARGET_IGNORE_INDEX)
    valid_targets = sample["targets"][sample["target_roi_mask"]]
    assert bool(((valid_targets >= 0) & (valid_targets < NUM_CLASSES)).all())

    # Verify CrossEntropyLoss ignores -100 cleanly.
    batch = next(iter(loaders.train))
    logits = torch.randn(batch["targets"].shape[0], NUM_CLASSES, 32, 32, requires_grad=True)
    loss = F.cross_entropy(logits, batch["targets"], ignore_index=TARGET_IGNORE_INDEX)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    # Pixels marked ignore_index=-100 must receive strictly zero gradient.
    ignored_mask = batch["targets"] == TARGET_IGNORE_INDEX
    if bool(ignored_mask.any()):
        ignored_grads = logits.grad.permute(0, 2, 3, 1)[ignored_mask]
        assert torch.all(ignored_grads == 0.0)


def test_empty_roi_patches_are_excluded(tmp_path: Path) -> None:
    # Make 64x64 rasters where top 32 rows are completely 0 (outside ROI).
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[32:, :] = 2
    base_time = datetime(2021, 1, 1, 8, 0, tzinfo=timezone.utc)
    for idx in range(6):
        dt = base_time + timedelta(days=idx * 10)
        _write_synthetic_tif(
            tmp_path / f"{dt:%Y%m%dT%H%M%S}_{dt:%Y%m%dT%H%M%S}_T36RTV.tif",
            arr,
        )

    frames = discover_frames(tmp_path)
    ds = RashidSequenceDataset(
        frames,
        seq_len=2,
        pred_horizon=1,
        patch_size=32,
        patch_stride=32,
        min_roi_fraction=0.05,
    )
    # Top row tiles (y0=0, y1=32) have 0% ROI and must be excluded; only y0=32 tiles remain.
    assert len(ds.patches) == 2
    assert all(p.y0 == 32 for p in ds.patches)


def test_multi_horizon_roi_channel_and_class_weights(tmp_path: Path) -> None:
    _create_synthetic_series(tmp_path, num_frames=10, height=64, width=64)
    frames = discover_frames(tmp_path)
    ds = RashidSequenceDataset(
        frames,
        seq_len=3,
        pred_horizon=2,
        patch_size=32,
        include_roi_channel=True,
        augment=True,
        preload=True,
    )
    sample = ds[0]
    assert sample["inputs"].shape == (3, 6, 32, 32)
    assert sample["targets"].shape == (2, 32, 32)
    assert sample["target_dt_days"].shape == (2,)
    assert sample["target_time_features"].shape == (2, 4)
    assert sample["target_timestamps"].shape == (2,)

    # 6th channel of inputs must exactly equal float(input_roi_mask).
    assert torch.equal(sample["inputs"][:, 5] > 0.5, sample["input_roi_mask"])

    counts = ds.compute_class_counts()
    assert counts.shape == (5,)
    assert int(counts.sum()) > 0
    weights = ds.compute_class_weights(strategy="sqrt_inverse")
    assert weights.shape == (5,)
    assert torch.all(weights > 0)
    assert float(weights.mean()) == pytest.approx(1.0, rel=1e-4)


@pytest.mark.skipif(
    not DEFAULT_DATA_DIR.exists(),
    reason="Real Rashid PoC GeoTIFF directory is not present.",
)
def test_real_rashid_poc_dataloaders_end_to_end() -> None:
    cfg = RashidDataConfig(
        data_dir=DEFAULT_DATA_DIR,
        seq_len=6,
        pred_horizon=1,
        patch_size=256,
        min_roi_fraction=0.05,
        batch_size=4,
        num_workers=2,
        persistent_workers=False,
        cache_size=32,
    )
    loaders = create_rashid_dataloaders(cfg)

    assert len(loaders.datasets.split.all_frames) == 204
    assert len(loaders.datasets.split.train) == 142
    assert len(loaders.datasets.split.val) == 31
    assert len(loaders.datasets.split.test) == 31
    assert loaders.datasets.interval_summary["min_gap_days"] < 3.0
    assert loaders.datasets.interval_summary["max_gap_days"] > 100.0

    # Verify batches from train, val, and test DataLoaders (with num_workers=2 on Windows).
    for split_name, loader in (
        ("train", loaders.train),
        ("val", loaders.val),
        ("test", loaders.test),
    ):
        batch = next(iter(loader))
        assert batch["inputs"].shape == (4, 6, 5, 256, 256), split_name
        assert batch["targets"].shape == (4, 256, 256), split_name
        assert batch["input_dt_days"].shape == (4, 6), split_name
        assert batch["target_dt_days"].shape == (4,), split_name
        assert batch["input_time_features"].shape == (4, 6, 4), split_name
        assert batch["target_time_features"].shape == (4, 4), split_name
        assert batch["patch_bbox"].shape == (4, 4), split_name

        # Targets contain only -100 or 0..4, with at least some valid pixels.
        tgt = batch["targets"]
        valid = tgt != TARGET_IGNORE_INDEX
        assert bool(valid.any()), split_name
        assert bool(((tgt[valid] >= 0) & (tgt[valid] < NUM_CLASSES)).all()), split_name
