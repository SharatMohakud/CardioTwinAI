"""A compact 1D convolutional network for 12-lead ECGs."""
from __future__ import annotations

import torch
from torch import nn

from data_engineering.ptbxl import SUPERCLASSES
from models.ecg.signal import LEADS


class EcgNet(nn.Module):
    """Five convolution blocks, global average pooling and one output (logit) per superclass.

    The per-lead mean and standard deviation of the training set are part of the saved
    weights, so a prediction always uses the same scaling as training.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 128, 256),
        kernel: int = 9,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.register_buffer("lead_mean", torch.zeros(len(LEADS), 1))
        self.register_buffer("lead_std", torch.ones(len(LEADS), 1))
        blocks: list[nn.Module] = []
        before = len(LEADS)
        for size in channels:
            blocks += [
                nn.Conv1d(before, size, kernel, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            before = size
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(before, len(SUPERCLASSES)))

    def set_scaling(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.lead_mean.copy_(mean.reshape(-1, 1))
        self.lead_std.copy_(std.reshape(-1, 1))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """signals: batch x 12 leads x samples, in millivolts."""
        scaled = (signals - self.lead_mean) / self.lead_std
        return self.head(self.blocks(scaled).mean(dim=2))
