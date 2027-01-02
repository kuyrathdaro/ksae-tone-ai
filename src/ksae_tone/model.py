"""Frame-wise structured chord classifier (root, quality, and bass heads)."""

import torch
from torch import nn

from .chords import BASSES, QUALITIES, ROOTS


class ChordNet(nn.Module):
    """2D convolutions over the CQT, then dilated temporal convolutions with 3 output heads.

    Convolutional only, so it accepts any number of frames and exports cleanly to ONNX.
    Input: (batch, frames, n_bins).
    Output: tuple of ``(root_logits, quality_logits, bass_logits)`` with shapes
    ``(batch, frames, 13)``, ``(batch, frames, 14)``, ``(batch, frames, 13)``.
    """

    def __init__(self, n_bins: int, channels: int = 32, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.config = {
            "n_bins": n_bins, "channels": channels, "hidden": hidden, "dropout": dropout
        }
        self.input_norm = nn.BatchNorm1d(n_bins)
        self.spectral = nn.Sequential(
            nn.Conv2d(1, channels, 5, padding=2),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )
        self.project = nn.Conv1d(channels * (n_bins // 4), hidden, 1)
        self.temporal = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for dilation in (1, 2, 4, 8, 16)
        )
        self.root_head = nn.Conv1d(hidden, len(ROOTS), 1)
        self.quality_head = nn.Conv1d(hidden, len(QUALITIES), 1)
        self.bass_head = nn.Conv1d(hidden, len(BASSES), 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.input_norm(features.transpose(1, 2)).transpose(1, 2)
        x = self.spectral(x.unsqueeze(1))  # (batch, channels, frames, bins)
        x = self.project(x.transpose(2, 3).flatten(1, 2))
        for block in self.temporal:
            x = x + block(x)
        return (
            self.root_head(x).transpose(1, 2),
            self.quality_head(x).transpose(1, 2),
            self.bass_head(x).transpose(1, 2),
        )
