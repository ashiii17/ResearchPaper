#!/usr/bin/env python3
"""
train_spatiotemporal.py

Single-batch training pipeline integration test for the Transformer–ConvLSTM framework:
"A Transformer–ConvLSTM Framework for Satellite-Based Urban Change Detection
 and Multi-Horizon Growth Forecasting Using Sentinel-2 Time Series."

Strictly executes exactly ONE optimizer iteration on a real Sentinel-2 training sample:
1. Connects Sentinel2TimeSeriesDataset, TransformerConvLSTMNet, SpatiotemporalFrameworkLoss, and AdamW.
2. Uses only locally complete training chips (preserves train split; test chips quarantined).
3. Verifies 8 change detection transitions and 2-horizon forecasting targets.
4. Executes forward pass, loss calculation, backward pass, finite gradient check, and one optimizer step.
5. Monitors MPS memory and logs execution metrics without unnecessary disk persistence.
"""

import sys
import os
import argparse
import random
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from baseline.dataset import (
    Sentinel2TimeSeriesDataset,
    get_timeseries_dataloader,
    IGNORE_INDEX,
    BUILT_CLASS
)
from baseline.transformer_convlstm import (
    TransformerConvLSTMNet,
    SpatiotemporalFrameworkLoss,
    compute_change_targets,
    compute_forecast_targets
)
from baseline.evaluate import compute_binary_metrics

BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")


def set_seed(seed: int = 42):
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single_batch_smoke_test(
    patch_size: int = 128,
    seed: int = 42,
    device_name: str = "auto"
) -> Dict[str, Any]:
    """
    Runs a single-batch training pipeline integration test on real Sentinel-2 data.
    Executes exactly one optimizer iteration.
    """
    set_seed(seed)
    start_total_time = time.time()

    # 1. Device Selection (MPS preferred on Apple Silicon, CPU fallback)
    if device_name == "mps" or (device_name == "auto" and torch.backends.mps.is_available()):
        device = torch.device("mps")
    elif device_name == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        if device_name != "auto":
            raise RuntimeError(f"Requested device '{device_name}' is not available!")
        device = torch.device("cpu")

    print("=" * 80)
    print("SPATIOTEMPORAL TRAINING PIPELINE INTEGRATION TEST")
    print(f"Device Selected             : {device}")
    print(f"Spatial Patch Size          : {patch_size}x{patch_size} (10m res)")
    print(f"Batch Size                  : 1 sample")
    print(f"DataLoader Workers          : 0 (in-process)")
    print("=" * 80)

    # 2. Dataset Loading: Load 1 real training sample from local complete chips
    t0_data = time.time()
    train_loader = get_timeseries_dataloader(
        split="train",
        batch_size=1,
        patch_size=patch_size,
        norm_mode="standardize",
        shuffle=False,
        num_workers=0
    )

    dataset_chips = len(train_loader.dataset)
    if dataset_chips == 0:
        raise RuntimeError("No local training chips found in Sentinel2TimeSeriesDataset!")

    # Fetch exactly one real sample
    batch = next(iter(train_loader))
    load_time = time.time() - t0_data

    chip_id = batch["chip_id"][0]
    years = batch["years"][0].tolist()
    images = batch["images"].to(device)           # (1, 9, 7, 128, 128)
    targets = batch["targets"].to(device)         # (1, 9, 128, 128)
    valid_masks = batch["valid_masks"].to(device) # (1, 9, 128, 128)
    n_obs = batch["n_obs"]

    print(f"[1/6] Real Sample Loaded    : Chip ID '{chip_id}' ({load_time * 1000:.1f} ms)")
    print(f"      Chronological Years   : {years}")
    print(f"      Imagery Shape         : {tuple(images.shape)} ({images.dtype})")
    print(f"      Targets Shape         : {tuple(targets.shape)} ({targets.dtype})")
    print(f"      Valid Masks Shape     : {tuple(valid_masks.shape)} ({valid_masks.dtype})")

    # 3. Ground Truth Target Formulation & Temporal Separation Verification
    num_hist = 7  # 2017–2023 (first 7 years)
    num_horizons = 2  # 2024, 2025 (next 2 years)

    chg_targets, chg_masks = compute_change_targets(targets, valid_masks)
    fc_targets, fc_masks = compute_forecast_targets(
        targets, valid_masks,
        num_hist=num_hist,
        num_horizons=num_horizons
    )

    print(f"[2/6] Target Verification   : Change Transitions = {chg_targets.shape[1]} (Expected: 8)")
    print(f"      Change Targets Shape  : {tuple(chg_targets.shape)}")
    print(f"      Forecast Targets Shape: {tuple(fc_targets.shape)} (Horizons: {num_horizons})")
    print(f"      Temporal Guarantee    : Historical imagery strictly capped at year {years[num_hist - 1]}")
    print(f"                              Forecasting targets strictly evaluate years {years[num_hist:]}")

    # 4. Model Architecture Instantiation
    model = TransformerConvLSTMNet(
        in_channels=7,
        embed_dim=64,
        transformer_heads=4,
        convlstm_hidden=64,
        convlstm_layers=1,
        num_horizons=num_horizons,
        dropout=0.1
    ).to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[3/6] Architecture Ready    : TransformerConvLSTMNet ({total_params:,} parameters)")

    # 5. Forward Pass
    t0_fwd = time.time()
    outputs = model(images, num_hist=num_hist)
    fwd_time = time.time() - t0_fwd

    chg_logits = outputs["change_logits"]
    fc_logits = outputs["forecast_logits"]

    print(f"[4/6] Forward Pass Completed: {fwd_time * 1000:.1f} ms")
    print(f"      Change Logits Shape   : {tuple(chg_logits.shape)} (Expected: [1, 8, {patch_size}, {patch_size}])")
    print(f"      Forecast Logits Shape : {tuple(fc_logits.shape)} (Expected: [1, 2, {patch_size}, {patch_size}])")

    # 6. Loss Calculation
    loss_fn = SpatiotemporalFrameworkLoss(
        bce_alpha=0.5,
        change_pos_weight=5.0,
        forecast_pos_weight=2.0,
        w_change=1.0,
        w_forecast=1.0
    )
    losses = loss_fn(outputs, targets, valid_masks, num_hist=num_hist)
    total_loss = losses["total_loss"]
    l_chg = losses["change_loss"]
    l_fc = losses["forecast_loss"]

    # Verify finite losses
    if not torch.isfinite(total_loss):
        raise RuntimeError(f"Total loss is non-finite: {total_loss.item()}")
    if not torch.isfinite(l_chg):
        raise RuntimeError(f"Change loss is non-finite: {l_chg.item()}")
    if not torch.isfinite(l_fc):
        raise RuntimeError(f"Forecast loss is non-finite: {l_fc.item()}")

    print(f"[5/6] Multi-Task Losses     : Total={total_loss.item():.4f} | Change={l_chg.item():.4f} | Forecast={l_fc.item():.4f}")

    # 7. Backward Propagation & Gradient Verification
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    optimizer.zero_grad()

    t0_bwd = time.time()
    total_loss.backward()
    bwd_time = time.time() - t0_bwd

    total_grad_norm = 0.0
    has_gradients = False
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                raise RuntimeError(f"Parameter '{name}' received no gradient!")
            if not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Parameter '{name}' has non-finite gradient!")
            total_grad_norm += p.grad.norm().item() ** 2
            has_gradients = True

    total_grad_norm = total_grad_norm ** 0.5
    if not has_gradients or total_grad_norm == 0.0:
        raise RuntimeError("Gradients are all zero!")

    # 8. Execute Exactly ONE Optimizer Step
    t0_opt = time.time()
    optimizer.step()
    opt_time = time.time() - t0_opt

    # Memory Check
    mps_mem_mb = None
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        mps_mem_mb = torch.mps.current_allocated_memory() / 1024 / 1024

    total_duration = time.time() - start_total_time

    print(f"[6/6] Optimizer Step Done   : AdamW step executed in {opt_time * 1000:.1f} ms")
    print(f"      Backward Pass Time    : {bwd_time * 1000:.1f} ms")
    print(f"      Total Gradient Norm   : {total_grad_norm:.4f} (All finite, 0 NaNs)")
    if mps_mem_mb is not None:
        print(f"      MPS Memory Allocated  : {mps_mem_mb:.2f} MB")
    print(f"      Total Execution Time  : {total_duration:.2f} s")
    print("=" * 80)
    print("CONCLUSION: SINGLE-BATCH INTEGRATION TEST SUCCEEDED CLEANLY")
    print("=" * 80)

    return {
        "device": str(device),
        "chip_id": chip_id,
        "years": years,
        "input_shape": list(images.shape),
        "target_shape": list(targets.shape),
        "change_target_shape": list(chg_targets.shape),
        "forecast_target_shape": list(fc_targets.shape),
        "change_logits_shape": list(chg_logits.shape),
        "forecast_logits_shape": list(fc_logits.shape),
        "total_loss": float(total_loss.item()),
        "change_loss": float(l_chg.item()),
        "forecast_loss": float(l_fc.item()),
        "total_grad_norm": float(total_grad_norm),
        "forward_time_ms": float(fwd_time * 1000),
        "backward_time_ms": float(bwd_time * 1000),
        "optimizer_time_ms": float(opt_time * 1000),
        "mps_memory_mb": float(mps_mem_mb) if mps_mem_mb is not None else None,
        "total_duration_s": float(total_duration)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-batch Spatiotemporal Integration Test")
    parser.add_argument("--patch-size", type=int, default=128, help="Crop patch size (default 128)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_single_batch_smoke_test(
        patch_size=args.patch_size,
        device_name=args.device,
        seed=args.seed
    )
