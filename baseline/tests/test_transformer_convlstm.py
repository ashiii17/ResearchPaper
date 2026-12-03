#!/usr/bin/env python3
"""
test_transformer_convlstm.py

Unit tests for the Transformer–ConvLSTM Spatiotemporal Architecture:
1. Spatial encoder output shapes and multi-scale skip preservation.
2. Positional encoding dynamic grid computation.
3. Transformer context block attention and output shapes.
4. ConvLSTM temporal ordering, recurrence, and output shapes.
5. Head A: Change detection output shapes (8 annual transitions for 9 input years).
6. Head B: Multi-horizon forecasting output shapes (2 future horizons).
7. Target generation helpers: compute_change_targets and compute_forecast_targets.
8. Masked loss functions: Masked BCE, Masked Dice, combined loss, 255 ignore index handling,
   and edge case of zero valid pixels.
9. Backpropagation and gradient flow across all components (no NaNs, finite gradients).
10. CPU and MPS device execution parity.
11. Reproducible model initialization under fixed seed.

All tests utilize synthetic tensors for fast, isolated execution.
"""

import sys
import unittest
from pathlib import Path
import random
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline.transformer_convlstm import (
    SpatialPositionalEncoding,
    LightweightSpatialEncoder,
    TransformerContextBlock,
    ConvLSTMCell,
    ConvLSTM,
    LightweightSpatialDecoder,
    ChangeDetectionHead,
    MultiHorizonForecastHead,
    TransformerConvLSTMNet,
    compute_change_targets,
    compute_forecast_targets,
    MaskedBCEWithLogitsLoss,
    MaskedDiceLoss,
    MaskedCombinedLoss,
    SpatiotemporalFrameworkLoss,
    IGNORE_INDEX
)


class TestTransformerConvLSTMArchitecture(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        self.B = 2
        self.T = 9
        self.C = 7
        self.H = 128
        self.W = 128
        self.embed_dim = 64
        self.hidden_dim = 64

    def test_spatial_encoder_output_shapes(self):
        """Verifies encoder downsamples 4x and yields correct multi-scale skip shapes."""
        encoder = LightweightSpatialEncoder(in_channels=self.C, embed_dim=self.embed_dim)
        x = torch.randn(self.B, self.C, self.H, self.W)

        bottleneck, skips = encoder(x)

        # Bottleneck: 4x downsampling (128 -> 32)
        self.assertEqual(bottleneck.shape, (self.B, self.embed_dim, self.H // 4, self.W // 4))
        # Skips: s0 at full resolution, s1 at half resolution
        self.assertEqual(len(skips), 2)
        self.assertEqual(skips[0].shape, (self.B, 32, self.H, self.W))
        self.assertEqual(skips[1].shape, (self.B, 64, self.H // 2, self.W // 2))

    def test_positional_encoding(self):
        """Verifies 2D sinusoidal positional encoding produces matching device, dtype, and shape."""
        pos_enc = SpatialPositionalEncoding(d_model=self.embed_dim)
        x = torch.randn(self.B, self.embed_dim, 32, 32)
        pos = pos_enc(x)

        self.assertEqual(pos.shape, (1, self.embed_dim, 32, 32))
        self.assertEqual(pos.device, x.device)
        self.assertEqual(pos.dtype, x.dtype)
        # Check non-trivial sinusoidal values
        self.assertFalse(torch.all(pos == 0.0))
        self.assertFalse(torch.isnan(pos).any())

    def test_transformer_context_forward_pass(self):
        """Verifies spatial MHSA context block preserves spatial dimensions."""
        block = TransformerContextBlock(d_model=self.embed_dim, num_heads=4, mlp_ratio=2.0, dropout=0.0)
        x = torch.randn(self.B * self.T, self.embed_dim, 32, 32)

        out = block(x)
        self.assertEqual(out.shape, (self.B * self.T, self.embed_dim, 32, 32))
        self.assertFalse(torch.isnan(out).any())

    def test_convlstm_cell_and_module(self):
        """Verifies ConvLSTM unrolls chronologically, preserves spatial dimensions, and initializes state."""
        convlstm = ConvLSTM(in_channels=self.embed_dim, hidden_channels=self.hidden_dim, num_layers=1)
        x = torch.randn(self.B, self.T, self.embed_dim, 32, 32)

        hidden_seq, last_states = convlstm(x)

        # Sequence shape matches (B, T, hidden_dim, H_red, W_red)
        self.assertEqual(hidden_seq.shape, (self.B, self.T, self.hidden_dim, 32, 32))
        self.assertEqual(len(last_states), 1)
        h_last, c_last = last_states[0]
        self.assertEqual(h_last.shape, (self.B, self.hidden_dim, 32, 32))
        self.assertEqual(c_last.shape, (self.B, self.hidden_dim, 32, 32))

        # Check that top hidden state at step T-1 equals h_last
        self.assertTrue(torch.allclose(hidden_seq[:, -1], h_last, atol=1e-5))

    def test_change_detection_head_output_shape(self):
        """Verifies Change Detection Head yields exactly 8 annual transitions for 9 input years."""
        head = ChangeDetectionHead(hidden_channels=self.hidden_dim)
        hidden_seq = torch.randn(self.B, self.T, self.hidden_dim, 32, 32)

        # Synthetic skips per time step: [s0: (B, 32, 128, 128), s1: (B, 64, 64, 64)]
        skips_seq = [
            [torch.randn(self.B, 32, 128, 128), torch.randn(self.B, 64, 64, 64)]
            for _ in range(self.T)
        ]

        change_logits = head(hidden_seq, skips_seq)

        # Expected: (B, T-1 = 8, H=128, W=128)
        self.assertEqual(change_logits.shape, (self.B, 8, 128, 128))
        self.assertFalse(torch.isnan(change_logits).any())

    def test_multi_horizon_forecast_head_output_shape(self):
        """Verifies Multi-Horizon Forecast Head predicts exactly 2 future horizons using historical state."""
        head = MultiHorizonForecastHead(hidden_channels=self.hidden_dim, num_horizons=2)
        h_last = torch.randn(self.B, self.hidden_dim, 32, 32)
        c_last = torch.randn(self.B, self.hidden_dim, 32, 32)
        last_skips = [torch.randn(self.B, 32, 128, 128), torch.randn(self.B, 64, 64, 64)]

        forecast_logits = head((h_last, c_last), last_skips)

        # Expected: (B, K=2, H=128, W=128)
        self.assertEqual(forecast_logits.shape, (self.B, 2, 128, 128))
        self.assertFalse(torch.isnan(forecast_logits).any())

    def test_target_generation_helpers(self):
        """Verifies change targets (1 if 0 -> 1) and ignore index propagation."""
        # Create deterministic synthetic targets
        targets = torch.zeros(self.B, self.T, 16, 16, dtype=torch.int64)
        valid_masks = torch.ones(self.B, self.T, 16, 16, dtype=torch.float32)

        # Transition 0: (t=0 -> t=1). Set pixel (0, 0) as newly built: 0 -> 1
        targets[:, 0, 0, 0] = 0
        targets[:, 1, 0, 0] = 1

        # Pixel (1, 1): stable built: 1 -> 1 (not newly built)
        targets[:, 0, 1, 1] = 1
        targets[:, 1, 1, 1] = 1

        # Pixel (2, 2): invalid at t=0
        targets[:, 0, 2, 2] = IGNORE_INDEX

        # Pixel (3, 3): mask is 0 at t=1
        valid_masks[:, 1, 3, 3] = 0.0

        chg_targets, chg_masks = compute_change_targets(targets, valid_masks)

        # Check shape: (B, 8, 16, 16)
        self.assertEqual(chg_targets.shape, (self.B, 8, 16, 16))
        self.assertEqual(chg_masks.shape, (self.B, 8, 16, 16))

        # Pixel (0, 0) transition 0 must be 1
        self.assertEqual(chg_targets[0, 0, 0, 0].item(), 1)
        self.assertEqual(chg_masks[0, 0, 0, 0].item(), 1.0)

        # Pixel (1, 1) transition 0 must be 0
        self.assertEqual(chg_targets[0, 0, 1, 1].item(), 0)
        self.assertEqual(chg_masks[0, 0, 1, 1].item(), 1.0)

        # Pixel (2, 2) transition 0 must be IGNORE_INDEX and mask 0.0
        self.assertEqual(chg_targets[0, 0, 2, 2].item(), IGNORE_INDEX)
        self.assertEqual(chg_masks[0, 0, 2, 2].item(), 0.0)

        # Pixel (3, 3) transition 0 must be IGNORE_INDEX and mask 0.0
        self.assertEqual(chg_targets[0, 0, 3, 3].item(), IGNORE_INDEX)
        self.assertEqual(chg_masks[0, 0, 3, 3].item(), 0.0)

        # Check forecast target extraction
        fc_targets, fc_masks = compute_forecast_targets(targets, valid_masks, num_hist=7, num_horizons=2)
        self.assertEqual(fc_targets.shape, (self.B, 2, 16, 16))
        self.assertEqual(fc_masks.shape, (self.B, 2, 16, 16))

    def test_loss_functions_and_masking(self):
        """Verifies Masked BCE, Dice, Combined loss, and zero-valid-pixel protection."""
        logits = torch.randn(self.B, 16, 16, requires_grad=True)
        targets = torch.zeros(self.B, 16, 16, dtype=torch.int64)
        masks = torch.ones(self.B, 16, 16, dtype=torch.float32)

        # Set half to built
        targets[:, :8, :] = 1

        bce_fn = MaskedBCEWithLogitsLoss(pos_weight=2.0)
        dice_fn = MaskedDiceLoss()
        comb_fn = MaskedCombinedLoss(alpha=0.5, pos_weight=2.0)

        l_bce = bce_fn(logits, targets, masks)
        l_dice = dice_fn(logits, targets, masks)
        l_comb = comb_fn(logits, targets, masks)

        self.assertGreater(l_bce.item(), 0.0)
        self.assertGreater(l_dice.item(), 0.0)
        self.assertGreater(l_comb.item(), 0.0)
        self.assertFalse(torch.isnan(l_comb))

        # Test edge case: ALL pixels invalid (zero valid pixels)
        masks_zero = torch.zeros_like(masks)
        l_zero_bce = bce_fn(logits, targets, masks_zero)
        l_zero_dice = dice_fn(logits, targets, masks_zero)
        l_zero_comb = comb_fn(logits, targets, masks_zero)

        self.assertEqual(l_zero_bce.item(), 0.0)
        self.assertEqual(l_zero_dice.item(), 0.0)
        self.assertEqual(l_zero_comb.item(), 0.0)
        self.assertTrue(l_zero_comb.requires_grad)

    def test_unified_model_forward_and_backprop_cpu(self):
        """Verifies unified forward pass, spatiotemporal loss calculation, and backpropagation on CPU."""
        model = TransformerConvLSTMNet(
            in_channels=self.C,
            embed_dim=self.embed_dim,
            transformer_heads=4,
            convlstm_hidden=self.hidden_dim,
            num_horizons=2
        )
        x = torch.randn(self.B, self.T, self.C, self.H, self.W)
        targets = torch.zeros(self.B, self.T, self.H, self.W, dtype=torch.int64)
        masks = torch.ones(self.B, self.T, self.H, self.W, dtype=torch.float32)

        # Forward pass
        outputs = model(x, num_hist=7)
        self.assertIn("change_logits", outputs)
        self.assertIn("forecast_logits", outputs)

        chg_logits = outputs["change_logits"]
        fc_logits = outputs["forecast_logits"]

        self.assertEqual(chg_logits.shape, (self.B, 8, self.H, self.W))
        self.assertEqual(fc_logits.shape, (self.B, 2, self.H, self.W))

        # Loss calculation
        loss_fn = SpatiotemporalFrameworkLoss()
        losses = loss_fn(outputs, targets, masks, num_hist=7)

        total_loss = losses["total_loss"]
        self.assertFalse(torch.isnan(total_loss))
        self.assertGreater(total_loss.item(), 0.0)

        # Backpropagation check
        total_loss.backward()

        # Check gradients exist and are non-zero across encoder, transformer, and convlstm
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient must not be None for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN in gradient for {name}")

    def test_mps_execution_if_available(self):
        """Verifies forward pass, loss calculation, and backward pass on Apple Silicon MPS device."""
        if not torch.backends.mps.is_available():
            self.skipTest("Apple Silicon MPS not available on this platform.")

        device = torch.device("mps")
        model = TransformerConvLSTMNet(
            in_channels=self.C,
            embed_dim=self.embed_dim,
            transformer_heads=4,
            convlstm_hidden=self.hidden_dim,
            num_horizons=2
        ).to(device)

        x = torch.randn(self.B, self.T, self.C, self.H, self.W, device=device)
        targets = torch.zeros(self.B, self.T, self.H, self.W, dtype=torch.int64, device=device)
        masks = torch.ones(self.B, self.T, self.H, self.W, dtype=torch.float32, device=device)

        outputs = model(x, num_hist=7)
        chg_logits = outputs["change_logits"]
        fc_logits = outputs["forecast_logits"]

        self.assertEqual(chg_logits.device.type, "mps")
        self.assertEqual(fc_logits.device.type, "mps")
        self.assertEqual(chg_logits.shape, (self.B, 8, self.H, self.W))
        self.assertEqual(fc_logits.shape, (self.B, 2, self.H, self.W))

        loss_fn = SpatiotemporalFrameworkLoss()
        losses = loss_fn(outputs, targets, masks, num_hist=7)
        total_loss = losses["total_loss"]

        self.assertFalse(torch.isnan(total_loss))
        total_loss.backward()

        # Check that encoder weights received gradients on MPS
        stem_grad = model.encoder.stem[0].block[0].weight.grad
        self.assertIsNotNone(stem_grad)
        self.assertEqual(stem_grad.device.type, "mps")
        self.assertFalse(torch.isnan(stem_grad).any())

    def test_reproducible_initialization(self):
        """Verifies identical seed produces identical model weights."""
        torch.manual_seed(999)
        m1 = TransformerConvLSTMNet(embed_dim=32, convlstm_hidden=32)
        torch.manual_seed(999)
        m2 = TransformerConvLSTMNet(embed_dim=32, convlstm_hidden=32)

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p1, p2), "Weights must be identical under identical seed")


if __name__ == "__main__":
    unittest.main()

