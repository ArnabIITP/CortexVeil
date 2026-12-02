"""On-device EEG sanitization module: task-specific bandpass/spatial projection + adversarial filter."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import firwin

from src.preprocess import CANONICAL_CHANNELS

DEFAULT_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (1.5, 7.5),   # Low / MRCP / theta
    (7.5, 13.5),  # Sensorimotor mu
    (13.5, 31.0), # Sensorimotor beta
)

CORE_MOTOR_CHANNELS = [
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "FC5", "FC6", "CP5", "CP6",
]


def build_fir_filter_bank(
    n_channels: int,
    bands_hz: tuple[tuple[float, float], ...] = DEFAULT_BANDS_HZ,
    numtaps: int = 65,
    fs: float = 160.0,
) -> torch.Tensor:
    """Create depthwise FIR bandpass weight tensor of shape ``(n_channels * n_bands, 1, numtaps)``."""
    kernels = [
        firwin(numtaps, [lo, hi], pass_zero=False, fs=fs).astype(np.float32)
        for lo, hi in bands_hz
    ]
    bank = np.stack(kernels, axis=0)  # (n_bands, numtaps)
    # Repeat per channel so groups=n_channels applies all n_bands to each channel
    tiled = np.tile(bank, (n_channels, 1))  # (n_channels * n_bands, numtaps)
    return torch.from_numpy(tiled).unsqueeze(1)


def build_motor_subspace_basis(
    bottleneck_dim: int,
    ch_names: list[str] = CANONICAL_CHANNELS,
) -> np.ndarray:
    """Construct an orthonormal ``(bottleneck_dim, n_channels)`` basis anchored on motor channels."""
    n_ch = len(ch_names)
    name_to_idx = {name: i for i, name in enumerate(ch_names)}
    basis = np.zeros((bottleneck_dim, n_ch), dtype=np.float32)

    motor_indices = [name_to_idx[c] for c in CORE_MOTOR_CHANNELS if c in name_to_idx]
    rng = np.random.default_rng(42)
    for row in range(bottleneck_dim):
        if row < len(motor_indices):
            basis[row, motor_indices[row]] = 1.0
        else:
            basis[row] = rng.normal(0.0, 0.05, size=n_ch).astype(np.float32)
            for idx in motor_indices:
                basis[row, idx] += float(rng.normal(0.0, 0.25))

    # Orthonormalize rows via QR on transpose
    q, _ = np.linalg.qr(basis.T)
    return q[:, :bottleneck_dim].T.astype(np.float32)


class TemporalAdvBlock(nn.Module):
    """Lightweight depthwise-separable 1D residual block for adversarial representation filtering."""

    def __init__(self, channels: int, kernel_size: int = 25, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=pad,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.ELU(),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ELU(),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=pad,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
        )
        # Zero-init residual output so training starts cleanly from bandpass + spatial projection
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SignalSanitizer(nn.Module):
    """Task-preserving EEG sanitizer with spectral bandpass, spatial projection, and
    adversarial temporal filtering.

    Input/Output shape: ``(batch, 64, 640)`` standardized per channel.
    All ops are standard Conv1d / BatchNorm / ELU / elementwise ops for FP32 & INT8 ONNX export.
    """

    def __init__(
        self,
        n_channels: int = 64,
        bottleneck_dim: int = 16,
        fir_taps: int = 65,
        fs: float = 160.0,
        bands_hz: tuple[tuple[float, float], ...] = DEFAULT_BANDS_HZ,
        freeze_fir: bool = True,
        adv_blocks: int = 2,
        output_zscore: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.bottleneck_dim = bottleneck_dim
        self.n_bands = len(bands_hz)
        self.output_zscore = output_zscore

        # 1. Task-specific FIR spectral filter bank (attenuates <1.5 Hz and >31 Hz biometrics)
        self.bandpass = nn.Conv1d(
            n_channels,
            n_channels * self.n_bands,
            kernel_size=fir_taps,
            padding=fir_taps // 2,
            groups=n_channels,
            bias=False,
        )
        with torch.no_grad():
            self.bandpass.weight.copy_(
                build_fir_filter_bank(n_channels, bands_hz, numtaps=fir_taps, fs=fs)
            )
        if freeze_fir:
            self.bandpass.weight.requires_grad_(False)

        # Learnable per-channel spectral band weights (initialized to emphasize mu + beta + low MI)
        self.band_mix = nn.Conv1d(
            n_channels * self.n_bands,
            n_channels,
            kernel_size=1,
            groups=n_channels,
            bias=False,
        )
        with torch.no_grad():
            init_gains = torch.tensor([0.5, 1.0, 1.0], dtype=torch.float32)
            if len(init_gains) != self.n_bands:
                init_gains = torch.ones(self.n_bands, dtype=torch.float32)
            w_mix = init_gains.view(1, self.n_bands, 1).repeat(n_channels, 1, 1)
            self.band_mix.weight.copy_(w_mix)

        # 2. Task-specific spatial subspace projection (64 -> bottleneck_dim -> 64)
        self.spatial_down = nn.Conv1d(n_channels, bottleneck_dim, kernel_size=1, bias=False)
        self.spatial_up = nn.Conv1d(bottleneck_dim, n_channels, kernel_size=1, bias=False)

        basis = torch.from_numpy(build_motor_subspace_basis(bottleneck_dim))
        with torch.no_grad():
            self.spatial_down.weight.copy_(basis.unsqueeze(-1))
            self.spatial_up.weight.copy_(basis.T.unsqueeze(-1))

        # 3. Adversarial representation filter inside the latent motor subspace
        self.latent_norm = nn.BatchNorm1d(bottleneck_dim)
        self.adv_filter = nn.Sequential(
            *[
                TemporalAdvBlock(
                    bottleneck_dim,
                    kernel_size=25,
                    dilation=1 if i % 2 == 0 else 2,
                )
                for i in range(adv_blocks)
            ]
        )
        # Learnable temporal filter residual gate (initialized moderately so gradient flows cleanly)
        self.latent_skip = nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=1, bias=False)
        with torch.no_grad():
            self.latent_skip.weight.copy_(torch.eye(bottleneck_dim).unsqueeze(-1))

    def encode_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bandpass + spatial projection + adversarial filter, returning ``(B, r, T)``."""
        if x.ndim == 4:
            x = x.squeeze(1)
        xb = self.band_mix(self.bandpass(x))
        z = self.spatial_down(xb)
        z_norm = self.latent_norm(z)
        z_clean = self.latent_skip(z) + self.adv_filter(z_norm)
        return z_clean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sanitize raw EEG window ``(B, 64, T)`` -> sanitized EEG ``(B, 64, T)``."""
        z_clean = self.encode_latent(x)
        x_hat = self.spatial_up(z_clean)
        if not self.output_zscore:
            return x_hat
        mean = x_hat.mean(dim=-1, keepdim=True)
        var = ((x_hat - mean) ** 2).mean(dim=-1, keepdim=True)
        std = torch.sqrt(var + 1e-5)
        return (x_hat - mean) / std
