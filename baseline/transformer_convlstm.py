#!/usr/bin/env python3
"""
transformer_convlstm.py

Lightweight, Modular Transformer–ConvLSTM Architecture for Satellite Urban-Change
Detection and Multi-Horizon Growth Forecasting Using Sentinel-2 Time Series.

Project Title:
"A Transformer–ConvLSTM Framework for Satellite-Based Urban Change Detection
 and Multi-Horizon Growth Forecasting Using Sentinel-2 Time Series."

Key Modules:
1. LightweightSpatialEncoder:
   - 7-channel Sentinel-2 input (B2, B3, B4, B8, B11, B12, n_obs).
   - Downsamples spatial resolution (4x reduction) via residual convolutional blocks.
   - Preserves high-resolution multi-scale skip connections for segmentation decoders.
2. SpatialPositionalEncoding:
   - Dynamic 2D sinusoidal positional encoding for spatial grids of arbitrary size.
3. LightweightTemporalTransformer:
   - Multi-Head Self-Attention (MHSA) over reduced-resolution spatial tokens per time step.
   - Low embedding dimension (64) and small head count (4) to keep attention matrices small and M1-friendly.
4. ConvLSTMCell & ConvLSTM:
   - Chronological recurrent processing over annual feature maps (2017–2025).
   - Preserves 2D spatial feature topology with fused gate convolutions.
   - MPS-accelerated native operations with zero CPU fallbacks.
5. Head A: Consecutive-Year Change Detection:
   - Predicts newly built-up pixels across all T-1=8 annual transitions.
   - Transition formulation: target[t+1] == 1 AND target[t] == 0.
   - Valid only when both annual labels are valid.
6. Head B: Multi-Horizon Forecasting:
   - Predicts built-up maps for two future horizons (e.g., Year 8 and Year 9).
   - Strictly causal: relies only on historical imagery up to T_hist (e.g. 2017–2023).
   - Recurrently unrolls future states without leaking future imagery.
7. Masked Loss Functions:
   - Masked BCE with Logits (optional positive class weighting).
   - Masked Dice Loss.
   - Combined Spatiotemporal Framework Loss with zero-valid-pixel protection.
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255
BUILT_CLASS = 1
NON_BUILT_CLASS = 0


# -------------------------------------------------------------------------
# 1. Positional Encoding
# -------------------------------------------------------------------------

class SpatialPositionalEncoding(nn.Module):
    """
    2D Sinusoidal Positional Encoding for arbitrary spatial grids (H, W).
    Channels are split equally between vertical (y) and horizontal (x) coordinates.
    """
    def __init__(self, d_model: int, temperature: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be divisible by 2 for 2D encoding, got {d_model}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, C, H, W) where C == d_model.
        Returns:
            Positional encoding tensor of shape (1, d_model, H, W) matching device and dtype of x.
        """
        B, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        d_half = self.d_model // 2
        dim_t = torch.arange(0, d_half, 2, dtype=dtype, device=device)
        inv_freq = 1.0 / (self.temperature ** (dim_t / d_half))

        y = torch.arange(H, dtype=dtype, device=device)
        x_coord = torch.arange(W, dtype=dtype, device=device)

        # Outer product: (H, d_half / 2)
        sin_y = torch.sin(torch.einsum("i,j->ij", y, inv_freq))
        cos_y = torch.cos(torch.einsum("i,j->ij", y, inv_freq))
        pos_y = torch.stack([sin_y, cos_y], dim=-1).flatten(1)  # (H, d_half)

        sin_x = torch.sin(torch.einsum("i,j->ij", x_coord, inv_freq))
        cos_x = torch.cos(torch.einsum("i,j->ij", x_coord, inv_freq))
        pos_x = torch.stack([sin_x, cos_x], dim=-1).flatten(1)  # (W, d_half)

        # Broadcast into (1, d_model, H, W)
        pos_y = pos_y.unsqueeze(1).repeat(1, W, 1)  # (H, W, d_half)
        pos_x = pos_x.unsqueeze(0).repeat(H, 1, 1)  # (H, W, d_half)
        pos = torch.cat([pos_y, pos_x], dim=-1).permute(2, 0, 1).unsqueeze(0)  # (1, d_model, H, W)

        return pos


# -------------------------------------------------------------------------
# 2. Lightweight Spatial Encoder
# -------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Basic Conv2d => BatchNorm2d => GELU block."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Lightweight residual convolutional block."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class LightweightSpatialEncoder(nn.Module):
    """
    Compact CNN-based spatial feature extractor tailored for 7-channel Sentinel-2 inputs.
    
    Structure:
    - Stage 0 (H, W): in_ch (7) -> 32 channels. (Skip 0)
    - Stage 1 (H/2, W/2): downsampled 2x -> 64 channels. (Skip 1)
    - Stage 2 (H/4, W/4): downsampled 2x -> embed_dim (64) bottleneck.
    
    Preserves multi-scale skip connections for segmentation decoders while
    reducing resolution 4x to bound attention and ConvLSTM memory.
    """
    def __init__(self, in_channels: int = 7, embed_dim: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        # Stage 0: Full resolution (H, W)
        self.stem = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=3, stride=1, padding=1),
            ResidualBlock(32)
        )

        # Stage 1: Half resolution (H/2, W/2)
        self.down1 = nn.Sequential(
            ConvBlock(32, 64, kernel_size=3, stride=2, padding=1),
            ResidualBlock(64)
        )

        # Stage 2: Quarter resolution (H/4, W/4)
        self.down2 = nn.Sequential(
            ConvBlock(64, embed_dim, kernel_size=3, stride=2, padding=1),
            ResidualBlock(embed_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (B, 7, H, W).
        Returns:
            bottleneck: Tensor of shape (B, embed_dim, H/4, W/4).
            skips: List of [skip0: (B, 32, H, W), skip1: (B, 64, H/2, W/2)].
        """
        s0 = self.stem(x)         # (B, 32, H, W)
        s1 = self.down1(s0)       # (B, 64, H/2, W/2)
        bottleneck = self.down2(s1)  # (B, embed_dim, H/4, W/4)
        return bottleneck, [s0, s1]


# -------------------------------------------------------------------------
# 3. Lightweight Transformer Context Module
# -------------------------------------------------------------------------

class TransformerContextBlock(nn.Module):
    """
    Lightweight Spatial Self-Attention block over reduced-resolution feature maps.
    
    Operates on spatial tokens at 4x downsampled resolution (e.g. 32x32 = 1024 tokens for 128x128 patch).
    Keeps embedding dimension small (64) and attention heads modest (4) for M1 efficiency.
    """
    def __init__(self, d_model: int = 64, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.pos_enc = SpatialPositionalEncoding(d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        mlp_hidden = int(d_model * mlp_ratio)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (N, d_model, H_red, W_red) where N = B * T.
        Returns:
            Context-enhanced tensor of shape (N, d_model, H_red, W_red).
        """
        N, C, H, W = x.shape
        pos = self.pos_enc(x)
        x_with_pos = x + pos

        # Reshape to (N, H*W, d_model)
        tokens = x_with_pos.flatten(2).permute(0, 2, 1)  # (N, S, C)
        norm_tokens = self.norm1(tokens)

        # Self-attention with residual
        attn_out, _ = self.attn(norm_tokens, norm_tokens, norm_tokens)
        tokens = tokens + attn_out

        # MLP with residual
        tokens = tokens + self.mlp(self.norm2(tokens))

        # Reshape back to (N, C, H, W)
        out = tokens.permute(0, 2, 1).view(N, C, H, W)
        return out


# -------------------------------------------------------------------------
# 4. ConvLSTM Cell and Recurrent Temporal Module
# -------------------------------------------------------------------------

class ConvLSTMCell(nn.Module):
    """
    2D Convolutional LSTM cell.
    
    Equations:
        i_t = sigma(W_xi * x_t + W_hi * h_{t-1} + b_i)
        f_t = sigma(W_xf * x_t + W_hf * h_{t-1} + b_f)
        o_t = sigma(W_xo * x_t + W_ho * h_{t-1} + b_o)
        g_t = tanh(W_xg * x_t + W_hg * h_{t-1} + b_g)
        c_t = f_t * c_{t-1} + i_t * g_t
        h_t = o_t * tanh(c_t)
        
    Uses fused convolution for all 4 gates to optimize GPU kernel efficiency on Apple Silicon MPS.
    """
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        # Fused gate convolution: 4 * hidden_channels for i, f, o, g gates
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )
        self._init_biases()

    def _init_biases(self):
        # Initialize forget gate bias to 1.0 to retain long-term memory across 9-year spans
        with torch.no_grad():
            self.conv.bias.data.fill_(0.0)
            # Gate order: i, f, o, g
            hidden = self.hidden_channels
            self.conv.bias.data[hidden:2 * hidden].fill_(1.0)

    def init_hidden(self, batch_size: int, spatial_shape: Tuple[int, int],
                    device: torch.device, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = spatial_shape
        h = torch.zeros(batch_size, self.hidden_channels, H, W, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_channels, H, W, device=device, dtype=dtype)
        return h, c

    def forward(self, x: torch.Tensor,
                state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input feature map of shape (B, in_channels, H, W).
            state: Tuple of (h_{t-1}, c_{t-1}) each of shape (B, hidden_channels, H, W).
        Returns:
            Tuple of (h_t, c_t).
        """
        h_prev, c_prev = state
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv(combined)

        i_gate, f_gate, o_gate, g_gate = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        o = torch.sigmoid(o_gate)
        g = torch.tanh(g_gate)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM(nn.Module):
    """
    Multi-layer Convolutional LSTM processing annual feature sequences in strict chronological order.
    """
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int = 1, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers

        layers = []
        for i in range(num_layers):
            cur_in = in_channels if i == 0 else hidden_channels
            layers.append(ConvLSTMCell(cur_in, hidden_channels, kernel_size=kernel_size))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor,
                initial_states: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
                ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: Input sequence tensor of shape (B, T, in_channels, H, W).
            initial_states: Optional list of (h_0, c_0) states per layer.
        Returns:
            all_hidden: Sequence of top-layer hidden states of shape (B, T, hidden_channels, H, W).
            last_states: List of final (h_T, c_T) states per layer.
        """
        B, T, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        if initial_states is None:
            cur_states = [cell.init_hidden(B, (H, W), device, dtype) for cell in self.layers]
        else:
            cur_states = list(initial_states)

        cur_input = x  # (B, T, C, H, W)

        for l_idx, cell in enumerate(self.layers):
            h, c = cur_states[l_idx]
            hidden_seq = []
            for t in range(T):
                x_t = cur_input[:, t]  # (B, C, H, W)
                h, c = cell(x_t, (h, c))
                hidden_seq.append(h)
            cur_states[l_idx] = (h, c)
            # Top layer hidden sequence for subsequent layer input
            cur_input = torch.stack(hidden_seq, dim=1)  # (B, T, hidden_channels, H, W)

        return cur_input, cur_states


# -------------------------------------------------------------------------
# 5. Lightweight Spatial Decoder
# -------------------------------------------------------------------------

class LightweightSpatialDecoder(nn.Module):
    """
    Lightweight Decoder taking bottleneck features (H/4, W/4) and fusing multi-scale skip
    connections to reconstruct full-resolution (H, W) logits.
    
    Stage 1: Upsample 2x to (H/2, W/2) + fuse skip1 (64 channels) -> 48 channels
    Stage 2: Upsample 2x to (H, W) + fuse skip0 (32 channels) -> 32 channels
    Head: 1x1 Conv2d -> out_channels logits
    """
    def __init__(self, in_channels: int = 64, out_channels: int = 1):
        super().__init__()
        # Stage 1: (H/4 -> H/2)
        self.up1 = nn.ConvTranspose2d(in_channels, 48, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(
            ConvBlock(48 + 64, 48, kernel_size=3, padding=1),
            ResidualBlock(48)
        )

        # Stage 2: (H/2 -> H)
        self.up2 = nn.ConvTranspose2d(48, 32, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            ConvBlock(32 + 32, 32, kernel_size=3, padding=1),
            ResidualBlock(32)
        )

        # Output head
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Bottleneck features of shape (N, in_channels, H/4, W/4).
            skips: [skip0: (N, 32, H, W), skip1: (N, 64, H/2, W/2)].
        Returns:
            Logits tensor of shape (N, out_channels, H, W).
        """
        s0, s1 = skips
        x = self.up1(x)
        x = torch.cat([x, s1], dim=1)
        x = self.conv1(x)

        x = self.up2(x)
        x = torch.cat([x, s0], dim=1)
        x = self.conv2(x)

        logits = self.head(x)
        return logits


# -------------------------------------------------------------------------
# 6. Model Heads: Change Detection (Head A) & Forecasting (Head B)
# -------------------------------------------------------------------------

class ChangeDetectionHead(nn.Module):
    """
    Head A: Consecutive-Year Binary Urban Change Detection (Task B).
    
    Predicts newly built-up pixels across all T-1 consecutive year transitions:
        t -> t+1 for t in {0, ..., T-2}.
    For T=9 input years (2017–2025), exactly 8 transitions are evaluated.
    
    Features per transition:
        Concatenation of [h_t, h_{t+1}, |h_{t+1} - h_t|] -> 3 * hidden_channels.
    Reduced via a compact 1x1 projection, then decoded with skip connections.
    """
    def __init__(self, hidden_channels: int = 64):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU()
        )
        self.decoder = LightweightSpatialDecoder(in_channels=hidden_channels, out_channels=1)

    def forward(self, hidden_seq: torch.Tensor,
                skips_seq: List[List[torch.Tensor]]) -> torch.Tensor:
        """
        Args:
            hidden_seq: ConvLSTM hidden states of shape (B, T, hidden_channels, H/4, W/4).
            skips_seq: List of length T, where each entry is [s0, s1] for that time step.
        Returns:
            Change logits tensor of shape (B, T-1, H, W).
        """
        B, T, C, H_red, W_red = hidden_seq.shape
        num_transitions = T - 1

        all_transition_logits = []
        for t in range(num_transitions):
            h_t = hidden_seq[:, t]
            h_next = hidden_seq[:, t + 1]
            h_diff = torch.abs(h_next - h_t)

            feat = torch.cat([h_t, h_next, h_diff], dim=1)  # (B, 3*C, H_red, W_red)
            feat = self.fusion(feat)                         # (B, C, H_red, W_red)

            # Fuse average skips between t and t+1 to maintain boundary co-registration
            s0_avg = 0.5 * (skips_seq[t][0] + skips_seq[t + 1][0])
            s1_avg = 0.5 * (skips_seq[t][1] + skips_seq[t + 1][1])

            logits_t = self.decoder(feat, [s0_avg, s1_avg])  # (B, 1, H, W)
            all_transition_logits.append(logits_t.squeeze(1))

        # Shape: (B, num_transitions, H, W)
        return torch.stack(all_transition_logits, dim=1)


class MultiHorizonForecastHead(nn.Module):
    """
    Head B: Multi-Horizon Urban Growth Forecasting (Task C).
    
    Given historical Sentinel-2 observations up to year T_hist (e.g. 2017–2023, 7 years),
    forecasts binary built-up spatial maps for K future horizons:
        - Horizon 1 (e.g., Year 8 / 2024)
        - Horizon 2 (e.g., Year 9 / 2025)
        
    Strict Temporal Separation:
    - Never receives future imagery or future ground truth as inputs during forecasting.
    - Recurrently unrolls the final historical ConvLSTM state through a transition cell.
    - Decodes each future hidden state to full-resolution built-up logits.
    """
    def __init__(self, hidden_channels: int = 64, num_horizons: int = 2):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_horizons = num_horizons

        # Recurrent cell for unrolling future horizons
        self.future_cell = ConvLSTMCell(hidden_channels, hidden_channels, kernel_size=3)
        # Learnable step embedding representing unobserved future year transitions
        self.step_embed = nn.Parameter(torch.randn(1, hidden_channels, 1, 1) * 0.02)

        self.decoder = LightweightSpatialDecoder(in_channels=hidden_channels, out_channels=1)

    def forward(self, last_state: Tuple[torch.Tensor, torch.Tensor],
                last_skips: List[torch.Tensor],
                num_horizons: Optional[int] = None) -> torch.Tensor:
        """
        Args:
            last_state: Final historical ConvLSTM state (h_last, c_last) from year T_hist-1.
            last_skips: Multi-scale skip connections [s0, s1] from year T_hist-1.
            num_horizons: Number of future horizons to predict (defaults to self.num_horizons).
        Returns:
            Forecast logits tensor of shape (B, K, H, W).
        """
        K = num_horizons if num_horizons is not None else self.num_horizons
        h, c = last_state
        B, C, H_red, W_red = h.shape

        forecast_logits = []
        for k in range(K):
            # Input to future cell: current h modulated by step embedding
            step_in = h + self.step_embed.expand(B, -1, H_red, W_red)
            h, c = self.future_cell(step_in, (h, c))

            # Decode to full-resolution spatial mask (B, 1, H, W)
            # Reuses historical structural skips (roads, terrain, permanent boundaries)
            logits_k = self.decoder(h, last_skips)
            forecast_logits.append(logits_k.squeeze(1))

        # Shape: (B, K, H, W)
        return torch.stack(forecast_logits, dim=1)


# -------------------------------------------------------------------------
# 7. Unified Framework Architecture: TransformerConvLSTMNet
# -------------------------------------------------------------------------

class TransformerConvLSTMNet(nn.Module):
    """
    Unified Transformer–ConvLSTM Network for Satellite-Based Urban Change Detection
    and Multi-Horizon Growth Forecasting.
    
    Combines:
    1. LightweightSpatialEncoder: extracts multi-scale features, downsampling 4x.
    2. LightweightTemporalTransformer: applies spatial MHSA context on reduced tokens.
    3. ConvLSTM: chronological recurrent sequence modeling.
    4. ChangeDetectionHead (Head A): 8 annual consecutive change transitions.
    5. MultiHorizonForecastHead (Head B): K-horizon future built-up forecasting.
    """
    def __init__(
        self,
        in_channels: int = 7,
        embed_dim: int = 64,
        transformer_heads: int = 4,
        convlstm_hidden: int = 64,
        convlstm_layers: int = 1,
        num_horizons: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.convlstm_hidden = convlstm_hidden
        self.num_horizons = num_horizons

        # 1. Spatial Encoder
        self.encoder = LightweightSpatialEncoder(in_channels=in_channels, embed_dim=embed_dim)

        # 2. Transformer Context
        self.transformer = TransformerContextBlock(
            d_model=embed_dim,
            num_heads=transformer_heads,
            mlp_ratio=2.0,
            dropout=dropout
        )

        # 3. ConvLSTM Temporal Core
        self.convlstm = ConvLSTM(
            in_channels=embed_dim,
            hidden_channels=convlstm_hidden,
            num_layers=convlstm_layers,
            kernel_size=3
        )

        # 4. Heads
        self.change_head = ChangeDetectionHead(hidden_channels=convlstm_hidden)
        self.forecast_head = MultiHorizonForecastHead(
            hidden_channels=convlstm_hidden,
            num_horizons=num_horizons
        )

    def encode_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[List[torch.Tensor]]]:
        """
        Passes a multi-year sequence through the spatial encoder and Transformer context block.
        
        Args:
            x: Input sequence tensor of shape (B, T, C, H, W).
        Returns:
            context_seq: Tensor of shape (B, T, embed_dim, H/4, W/4).
            skips_seq: List of length T, containing [s0, s1] per time step.
        """
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)

        # 1. Spatial Encoder
        bottleneck, skips = self.encoder(x_flat)  # (B*T, embed_dim, H/4, W/4)

        # 2. Transformer Spatial Context
        context_flat = self.transformer(bottleneck)  # (B*T, embed_dim, H/4, W/4)

        H_red, W_red = context_flat.shape[2], context_flat.shape[3]
        context_seq = context_flat.view(B, T, self.embed_dim, H_red, W_red)

        # Reorganize skips per time step
        s0_seq = skips[0].view(B, T, 32, H, W)
        s1_seq = skips[1].view(B, T, 64, H // 2, W // 2)

        skips_seq = []
        for t in range(T):
            skips_seq.append([s0_seq[:, t], s1_seq[:, t]])

        return context_seq, skips_seq

    def forward_change(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes Task B: Predicts newly built-up change masks across all T-1 transitions.
        
        Args:
            x: Full sequence of Sentinel-2 imagery (B, T=9, C=7, H, W).
        Returns:
            Change logits of shape (B, 8, H, W).
        """
        context_seq, skips_seq = self.encode_sequence(x)
        hidden_seq, _ = self.convlstm(context_seq)
        change_logits = self.change_head(hidden_seq, skips_seq)
        return change_logits

    def forward_forecast(self, x_hist: torch.Tensor,
                         num_horizons: Optional[int] = None) -> torch.Tensor:
        """
        Executes Task C: Forecasts future built-up masks using historical imagery only.
        
        Args:
            x_hist: Historical Sentinel-2 imagery of shape (B, T_hist, C=7, H, W).
            num_horizons: Number of future steps to forecast (default 2).
        Returns:
            Forecast logits of shape (B, K, H, W).
        """
        context_seq, skips_seq = self.encode_sequence(x_hist)
        _, last_states = self.convlstm(context_seq)
        last_top_state = last_states[-1]
        last_skips = skips_seq[-1]

        forecast_logits = self.forecast_head(
            last_top_state,
            last_skips,
            num_horizons=num_horizons
        )
        return forecast_logits

    def forward(self, x: torch.Tensor, num_hist: int = 7) -> Dict[str, torch.Tensor]:
        """
        Unified forward pass computing both Task B (Change Detection) and Task C (Forecasting).
        
        Args:
            x: Complete annual sequence (B, T=9, C=7, H, W).
            num_hist: Number of historical years to feed to the forecasting head (default 7: 2017–2023).
        Returns:
            Dictionary with:
              'change_logits': (B, 8, H, W)
              'forecast_logits': (B, 2, H, W)
        """
        B, T, C, H, W = x.shape
        if num_hist >= T:
            raise ValueError(f"num_hist ({num_hist}) must be strictly less than total sequence length T ({T})")

        # Encode full sequence
        context_seq, skips_seq = self.encode_sequence(x)

        # 1. Change Detection over all T-1 transitions
        hidden_seq, _ = self.convlstm(context_seq)
        change_logits = self.change_head(hidden_seq, skips_seq)

        # 2. Multi-Horizon Forecasting using historical context up to num_hist
        hist_context = context_seq[:, :num_hist]
        _, hist_states = self.convlstm(hist_context)
        last_hist_state = hist_states[-1]
        last_hist_skips = skips_seq[num_hist - 1]

        forecast_logits = self.forecast_head(
            last_hist_state,
            last_hist_skips,
            num_horizons=self.num_horizons
        )

        return {
            "change_logits": change_logits,
            "forecast_logits": forecast_logits
        }


# -------------------------------------------------------------------------
# 8. Target Formulation Helpers
# -------------------------------------------------------------------------

def compute_change_targets(
    targets: torch.Tensor,
    valid_masks: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes ground truth targets and valid masks for consecutive-year change detection.
    
    Transition Rule:
        Newly Built (1): target[t+1] == 1 AND target[t] == 0.
        Stable / No Growth (0): Not newly built.
        Ignore (255): Either target is IGNORE_INDEX (255) OR either valid_mask is 0.0.
        
    Args:
        targets: Binary built-up targets of shape (B, T, H, W), where values in {0, 1, 255}.
        valid_masks: Valid pixel masks of shape (B, T, H, W), where values in {0.0, 1.0}.
    Returns:
        change_targets: Tensor of shape (B, T-1, H, W) with values in {0, 1, 255}.
        change_masks: Tensor of shape (B, T-1, H, W) with values in {0.0, 1.0}.
    """
    B, T, H, W = targets.shape
    num_transitions = T - 1

    change_targets = []
    change_masks = []

    for t in range(num_transitions):
        y_t = targets[:, t]
        y_next = targets[:, t + 1]
        m_t = valid_masks[:, t]
        m_next = valid_masks[:, t + 1]

        # Valid transition requires both pixels to be valid and not ignored
        is_valid = (m_t > 0.5) & (m_next > 0.5) & (y_t != IGNORE_INDEX) & (y_next != IGNORE_INDEX)

        # Newly built: was 0, became 1
        is_new_built = (y_t == 0) & (y_next == 1)

        target_t = torch.zeros_like(y_t, dtype=torch.int64)
        target_t[is_new_built & is_valid] = 1
        target_t[~is_valid] = IGNORE_INDEX

        mask_t = is_valid.float()

        change_targets.append(target_t)
        change_masks.append(mask_t)

    return torch.stack(change_targets, dim=1), torch.stack(change_masks, dim=1)


def compute_forecast_targets(
    targets: torch.Tensor,
    valid_masks: torch.Tensor,
    num_hist: int = 7,
    num_horizons: int = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts future ground truth built-up maps for the multi-horizon forecasting task.
    
    Args:
        targets: Complete targets tensor of shape (B, T, H, W).
        valid_masks: Complete masks tensor of shape (B, T, H, W).
        num_hist: Historical time steps (e.g. 7).
        num_horizons: Forecast horizons (e.g. 2).
    Returns:
        forecast_targets: Tensor of shape (B, K, H, W).
        forecast_masks: Tensor of shape (B, K, H, W).
    """
    B, T, H, W = targets.shape
    end_idx = num_hist + num_horizons
    if end_idx > T:
        raise ValueError(f"Requested horizons exceed sequence length: {num_hist} + {num_horizons} > {T}")

    fc_targets = targets[:, num_hist:end_idx].clone()
    fc_masks = valid_masks[:, num_hist:end_idx].clone()

    # Enforce consistency: if target is 255, mask must be 0.0
    fc_masks[fc_targets == IGNORE_INDEX] = 0.0

    return fc_targets, fc_masks


# -------------------------------------------------------------------------
# 9. Loss Functions
# -------------------------------------------------------------------------

class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy Loss with Logits computed strictly on valid pixels.
    Supports optional positive class weighting (pos_weight) for extreme class imbalance.
    Safely handles batches with zero valid pixels without crashing or producing NaNs.
    """
    def __init__(self, pos_weight: Optional[float] = None):
        super().__init__()
        self.pos_weight_val = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits of shape (...)
            targets: Integer targets in {0, 1, 255} of shape (...)
            valid_mask: Binary mask in {0.0, 1.0} of shape (...)
        """
        logits_flat = logits.reshape(-1)
        targets_flat = targets.reshape(-1).float()
        mask_flat = (valid_mask.reshape(-1) > 0.5) & (targets.reshape(-1) != IGNORE_INDEX)

        valid_logits = logits_flat[mask_flat]
        valid_targets = targets_flat[mask_flat]

        if valid_logits.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=logits.device, dtype=logits.dtype)

        pw = None
        if self.pos_weight_val is not None:
            pw = torch.tensor([self.pos_weight_val], device=logits.device, dtype=logits.dtype)

        return F.binary_cross_entropy_with_logits(valid_logits, valid_targets, pos_weight=pw)


class MaskedDiceLoss(nn.Module):
    """
    Dice Loss computed strictly on valid pixels:
        Dice = (2 * sum(p * y) + eps) / (sum(p) + sum(y) + eps)
        Loss = 1.0 - Dice
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).reshape(-1)
        targets_flat = targets.reshape(-1).float()
        mask_flat = (valid_mask.reshape(-1) > 0.5) & (targets.reshape(-1) != IGNORE_INDEX)

        valid_probs = probs[mask_flat]
        valid_targets = targets_flat[mask_flat]

        if valid_probs.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=logits.device, dtype=logits.dtype)

        intersection = torch.sum(valid_probs * valid_targets)
        cardinality = torch.sum(valid_probs) + torch.sum(valid_targets)
        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return 1.0 - dice


class MaskedCombinedLoss(nn.Module):
    """
    Linear combination of Masked BCE and Masked Dice Loss:
        L = alpha * L_bce + (1 - alpha) * L_dice
    """
    def __init__(self, alpha: float = 0.5, pos_weight: Optional[float] = None, eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.bce = MaskedBCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = MaskedDiceLoss(eps=eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        l_bce = self.bce(logits, targets, valid_mask)
        l_dice = self.dice(logits, targets, valid_mask)
        return self.alpha * l_bce + (1.0 - self.alpha) * l_dice


class SpatiotemporalFrameworkLoss(nn.Module):
    """
    Joint loss function for the Transformer–ConvLSTM framework:
        L_total = w_chg * L_change + w_fc * L_forecast
        
    Handles both Change Detection (8 transitions) and Multi-Horizon Forecasting (2 horizons).
    """
    def __init__(
        self,
        bce_alpha: float = 0.5,
        change_pos_weight: Optional[float] = 5.0,  # Extreme class imbalance compensation for annual change (<0.5%)
        forecast_pos_weight: Optional[float] = 2.0,
        w_change: float = 1.0,
        w_forecast: float = 1.0
    ):
        super().__init__()
        self.w_change = w_change
        self.w_forecast = w_forecast
        self.change_loss = MaskedCombinedLoss(alpha=bce_alpha, pos_weight=change_pos_weight)
        self.forecast_loss = MaskedCombinedLoss(alpha=bce_alpha, pos_weight=forecast_pos_weight)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        valid_masks: torch.Tensor,
        num_hist: int = 7
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: Dictionary with 'change_logits' and 'forecast_logits'.
            targets: Complete targets tensor (B, T, H, W).
            valid_masks: Complete masks tensor (B, T, H, W).
            num_hist: Number of historical years (default 7).
        Returns:
            Dictionary with 'total_loss', 'change_loss', and 'forecast_loss'.
        """
        change_logits = outputs["change_logits"]
        forecast_logits = outputs["forecast_logits"]

        # Compute ground truth targets
        chg_targets, chg_masks = compute_change_targets(targets, valid_masks)
        fc_targets, fc_masks = compute_forecast_targets(
            targets, valid_masks,
            num_hist=num_hist,
            num_horizons=forecast_logits.shape[1]
        )

        l_chg = self.change_loss(change_logits, chg_targets, chg_masks)
        l_fc = self.forecast_loss(forecast_logits, fc_targets, fc_masks)

        l_total = self.w_change * l_chg + self.w_forecast * l_fc

        return {
            "total_loss": l_total,
            "change_loss": l_chg,
            "forecast_loss": l_fc
        }

