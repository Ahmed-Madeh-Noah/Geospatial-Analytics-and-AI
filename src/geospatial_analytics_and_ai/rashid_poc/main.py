"""Starter entrypoint and teammate usage guide for the Rashid PoC DataLoaders.

This module demonstrates how to load the chronological Rashid Dynamic World LULC
GeoTIFF sequence, inspect irregular inter-frame intervals and ROI-filtered batches,
compute training class weights, and wire a minimal time-conditioned CRNN training
skeleton that properly ignores out-of-ROI pixels (``0`` -> ``TARGET_IGNORE_INDEX``).

Quickstart for your CRNN task
-----------------------------
1. Configure and build the DataLoaders::

       from geospatial_analytics_and_ai.rashid_poc import (
           NUM_CLASSES,
           TARGET_IGNORE_INDEX,
           RashidDataConfig,
           create_rashid_dataloaders,
       )

       cfg = RashidDataConfig(
           seq_len=6,              # number of past frames per input sequence
           pred_horizon=1,         # 1 = next-frame prediction, >1 = multi-step
           patch_size=256,         # spatial crop size (2745x1848 full grid -> 256x256 tiles)
           train_patch_stride=128, # overlapping patches during training (None => 256)
           batch_size=8,
           num_workers=2,          # Windows-safe lazy LRU cache per worker
       )
       loaders = create_rashid_dataloaders(cfg)

2. Inspect the tensors yielded by each batch (when ``pred_horizon == 1``)::

       batch["inputs"]               # (B, T, 5, H, W) float32 one-hot (0 outside ROI -> all zeros)
       batch["input_roi_mask"]       # (B, T, H, W) bool (True inside ROI)
       batch["targets"]              # (B, H, W) int64 in {0..4, -100} (-100 outside ROI)
       batch["target_roi_mask"]      # (B, H, W) bool (True inside ROI)
       batch["input_dt_days"]        # (B, T) float32 elapsed days between input frames
       batch["target_dt_days"]       # (B,) float32 lead days from last input frame to target
       batch["input_time_features"]  # (B, T, 4) float32 [dt_norm, log_dt_norm, doy_sin, doy_cos]
       batch["target_time_features"] # (B, 4) float32 [lead_dt_norm, log_lead_dt_norm, doy_sin, doy_cos]
       batch["input_timestamps"]     # (B, T) int64 UTC Unix epoch seconds
       batch["target_timestamps"]    # (B,) int64 UTC Unix epoch seconds
       batch["patch_bbox"]           # (B, 4) int64 [y0, x0, y1, x1] in full-raster coords

   Note: If ``pred_horizon > 1`` (or ``squeeze_single_horizon=False``), all target
   tensors retain their leading horizon dimension ``(B, pred_horizon, ...)``.

3. Handle class imbalance & out-of-ROI pixels in your loss::

       class_weights = loaders.datasets.train.compute_class_weights(strategy="sqrt_inverse")
       criterion = torch.nn.CrossEntropyLoss(
           weight=class_weights.to(device),
           ignore_index=TARGET_IGNORE_INDEX,  # excludes raw label 0 completely
       )

4. Use the irregular timing signals in your CRNN:
   Because acquisition gaps vary widely (~2 to 150 days), avoid assuming fixed
   step sizes. Feed ``input_time_features`` into each recurrent step (e.g., via
   concatenated spatial maps, FiLM scaling, or time-decay gating ``exp(-gamma * dt)``),
   and condition your prediction head on ``target_time_features`` / ``target_dt_days``
   so the model knows both the forecast lead time and the target season.

Run this file directly to inspect dataset statistics and verify one forward/backward pass::

    uv run python -m geospatial_analytics_and_ai.rashid_poc.main
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .constants import CLASS_NAMES, DEFAULT_DATA_DIR, NUM_CLASSES, TARGET_IGNORE_INDEX
from .datamodule import RashidDataConfig, RashidDataLoaders, create_rashid_dataloaders


class TimeConditionedCRNNStarter(nn.Module):
    """Minimal reference CRNN skeleton showing how to consume irregular-interval batches.

    Replace this starter block with your actual ConvLSTM / ConvGRU / U-Net-RNN
    architecture. It demonstrates:
      - Encoding spatial one-hot inputs + per-step temporal features ``(B, T, 4)``
      - Unrolling a recurrent spatial state across ``T`` variable-interval frames
      - Conditioning the decoder head on ``target_time_features`` ``(B, 4)``
      - Producing per-pixel logits ``(B, NUM_CLASSES, H, W)`` for ``CrossEntropyLoss``
    """

    def __init__(self, in_channels: int = NUM_CLASSES, hidden_channels: int = 32) -> None:
        super().__init__()
        # Concatenate 4 broadcast temporal features per input step -> (in_channels + 4).
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(in_channels + 4, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Lightweight ConvGRU-style gated recurrent update over spatial feature maps.
        self.gate_conv = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, padding=1)
        self.cand_conv = nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, padding=1)

        # Target decoder conditioned on target lead-time & seasonal features (4 channels).
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels + 4, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, NUM_CLASSES, kernel_size=1),
        )

    @staticmethod
    def _broadcast_time(time_vec: torch.Tensor, height: int, width: int) -> torch.Tensor:
        # (B, 4) -> (B, 4, H, W)
        return time_vec[:, :, None, None].expand(-1, -1, height, width)

    def forward(
        self,
        inputs: torch.Tensor,
        input_time_features: torch.Tensor,
        target_time_features: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for next-frame prediction (``pred_horizon=1``).

        Args:
            inputs: ``(B, T, C, H, W)`` float32 one-hot land-cover maps.
            input_time_features: ``(B, T, 4)`` float32 temporal encoding per input step.
            target_time_features: ``(B, 4)`` float32 temporal encoding for target frame.

        Returns:
            Logits of shape ``(B, NUM_CLASSES, H, W)`` aligned with ``targets`` ``0..4``.
        """
        batch_size, seq_len, _, height, width = inputs.shape
        hidden = torch.zeros(
            batch_size,
            self.cand_conv.out_channels,
            height,
            width,
            device=inputs.device,
            dtype=inputs.dtype,
        )

        for t in range(seq_len):
            t_map = self._broadcast_time(input_time_features[:, t], height, width)
            feat = self.spatial_encoder(torch.cat([inputs[:, t], t_map], dim=1))
            gates = torch.sigmoid(self.gate_conv(torch.cat([feat, hidden], dim=1)))
            reset_gate, update_gate = gates.chunk(2, dim=1)
            candidate = torch.tanh(self.cand_conv(torch.cat([feat, reset_gate * hidden], dim=1)))
            hidden = (1.0 - update_gate) * hidden + update_gate * candidate

        tgt_t_map = self._broadcast_time(target_time_features, height, width)
        return self.head(torch.cat([hidden, tgt_t_map], dim=1))


def summarize_dataloaders(loaders: RashidDataLoaders) -> None:
    """Print dataset splits, irregular interval stats, ROI patch counts, and class shares."""
    ds = loaders.datasets
    stats = ds.interval_summary
    split = ds.split
    roi_pct = float(ds.roi_mask.mean()) * 100.0

    print("=== Rashid PoC Dataset Summary ===")
    print(f"Total GeoTIFF scenes : {int(stats['num_frames'])}")
    print(
        f"Timeline span        : {split.all_frames[0].acquisition_time.date()} "
        f"-> {split.all_frames[-1].acquisition_time.date()} "
        f"({stats['total_span_days']:.1f} days)"
    )
    print(
        "Irregular gaps (days): "
        f"min={stats['min_gap_days']:.2f}, "
        f"median={stats['median_gap_days']:.2f}, "
        f"mean={stats['mean_gap_days']:.2f}, "
        f"max={stats['max_gap_days']:.2f}"
    )
    print(f"ROI valid pixels     : {int(ds.roi_mask.sum()):,} / {ds.roi_mask.size:,} ({roi_pct:.2f}%)")
    print(
        "Chronological split  : "
        f"train={len(split.train)} frames ({len(ds.train.windows)} windows x {len(ds.train.patches)} patches = {len(ds.train):,} samples), "
        f"val={len(split.val)} frames ({len(ds.val):,} samples), "
        f"test={len(split.test)} frames ({len(ds.test):,} samples)"
    )

    counts = ds.train.compute_class_counts()
    weights = ds.train.compute_class_weights(strategy="sqrt_inverse")
    total_valid = max(1, int(counts.sum().item()))
    print("\nTrain split class distribution (excluding raw 0 outside ROI):")
    for idx, name in enumerate(CLASS_NAMES):
        pct = 100.0 * float(counts[idx].item()) / total_valid
        print(f"  [{idx}] {name:<12s}: {int(counts[idx].item()):>11,d} px ({pct:6.2f}%) | sqrt_inv weight={float(weights[idx]):.3f}")


def verify_crnn_smoke_step(loaders: RashidDataLoaders, device: torch.device) -> None:
    """Run one starter CRNN forward + masked CrossEntropyLoss + backward smoke check."""
    batch = next(iter(loaders.train))
    print("\n=== Sample Batch Inspection ===")
    for key, value in batch.items():
        print(f"  {key:<22s}: shape={tuple(value.shape)!s:<20s} dtype={value.dtype}")

    inputs = batch["inputs"].to(device, non_blocking=True)
    targets = batch["targets"].to(device, non_blocking=True)
    in_time = batch["input_time_features"].to(device, non_blocking=True)
    tgt_time = batch["target_time_features"].to(device, non_blocking=True)

    in_channels = inputs.shape[2]
    model = TimeConditionedCRNNStarter(in_channels=in_channels, hidden_channels=32).to(device)
    class_weights = loaders.datasets.train.compute_class_weights(strategy="sqrt_inverse").to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=TARGET_IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # TODO(teammate): Replace this single-step smoke test with your full training & validation loop.
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs, in_time, tgt_time)
    loss = criterion(logits, targets)
    loss.backward()
    optimizer.step()

    valid_pixels = int((targets != TARGET_IGNORE_INDEX).sum().item())
    ignored_pixels = int((targets == TARGET_IGNORE_INDEX).sum().item())
    print("\n=== Smoke Training Step Passed ===")
    print(f"  Device         : {device}")
    print(f"  Logits shape   : {tuple(logits.shape)}")
    print(f"  Valid pixels   : {valid_pixels:,} | Ignored (-100) pixels: {ignored_pixels:,}")
    print(f"  Masked CE loss : {float(loss.item()):.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Rashid PoC DataLoaders and run a starter CRNN smoke step."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--include-roi-channel", action="store_true")
    parser.add_argument("--skip-smoke-step", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RashidDataConfig(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        pred_horizon=1,
        patch_size=args.patch_size,
        train_patch_stride=args.train_stride,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        include_roi_channel=args.include_roi_channel,
    )
    loaders = create_rashid_dataloaders(cfg)
    summarize_dataloaders(loaders)

    if not args.skip_smoke_step:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        verify_crnn_smoke_step(loaders, device)


if __name__ == "__main__":
    main()
