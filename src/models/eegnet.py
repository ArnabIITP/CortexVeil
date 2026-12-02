"""EEGNet architecture (Lawhern et al., 2018) for subject-ID and motor-imagery classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConstrainedConv2d(nn.Conv2d):
    """Conv2d with optional post-step max-norm weight constraint on the first two dims."""

    def __init__(self, *args, max_norm: float | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def apply_max_norm_(self) -> None:
        """Clamp filter L2 norms in-place to match EEGNet spatial/linear regularization."""
        if self.max_norm is None:
            return
        with torch.no_grad():
            norms = self.weight.norm(2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
            scale = (self.max_norm / norms).clamp(max=1.0)
            self.weight.mul_(scale)


class ConstrainedLinear(nn.Linear):
    """Linear layer with optional max-norm constraint across output rows."""

    def __init__(self, *args, max_norm: float | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def apply_max_norm_(self) -> None:
        """Clamp row L2 norms in-place."""
        if self.max_norm is None:
            return
        with torch.no_grad():
            norms = self.weight.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
            scale = (self.max_norm / norms).clamp(max=1.0)
            self.weight.mul_(scale)


class EEGNet(nn.Module):
    """Compact EEGNet supporting both 109-way Subject-ID attack and Motor-Imagery decoding.

    Expects inputs of shape ``(batch, channels, samples)`` or ``(batch, 1, channels, samples)``.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int | None = None,
        kern_length: int = 79,
        sep_kern_length: int = 15,
        pool1: int = 4,
        pool2: int = 8,
        dropout_rate: float = 0.25,
        spatial_max_norm: float | None = 1.0,
        linear_max_norm: float | None = 0.25,
    ) -> None:
        super().__init__()
        if F2 is None:
            F2 = F1 * D
        if kern_length % 2 == 0:
            kern_length += 1
        if sep_kern_length % 2 == 0:
            sep_kern_length += 1

        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        self.block1 = nn.Sequential(
            nn.Conv2d(
                1,
                F1,
                kernel_size=(1, kern_length),
                padding=(0, kern_length // 2),
                bias=False,
            ),
            nn.BatchNorm2d(F1),
            ConstrainedConv2d(
                F1,
                F1 * D,
                kernel_size=(n_channels, 1),
                groups=F1,
                bias=False,
                max_norm=spatial_max_norm,
            ),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool1)),
            nn.Dropout(dropout_rate),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(
                F1 * D,
                F1 * D,
                kernel_size=(1, sep_kern_length),
                padding=(0, sep_kern_length // 2),
                groups=F1 * D,
                bias=False,
            ),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool2)),
            nn.Dropout(dropout_rate),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat = self.block2(self.block1(dummy))
            self.feature_dim = int(feat.numel())

        self.classifier = ConstrainedLinear(
            self.feature_dim, n_classes, max_norm=linear_max_norm
        )

    def apply_constraints_(self) -> None:
        """Apply EEGNet max-norm weight constraints after optimizer step."""
        for module in self.modules():
            if isinstance(module, (ConstrainedConv2d, ConstrainedLinear)):
                module.apply_max_norm_()

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return flattened spatio-temporal feature vector before the linear head."""
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits."""
        feats = self.extract_features(x)
        return self.classifier(feats)
