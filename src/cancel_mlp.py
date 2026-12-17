"""Reusable PyTorch architecture for cancellation-risk prediction."""

import torch
import torch.nn as nn


class CancelRiskMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.input_dim = int(input_dim)

        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")

        self.network = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        # He / Kaiming initialization for all linear layers.
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu",
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


def expected_parameter_count(input_dim):

    return (
        (input_dim * 64 + 64)
        + (2 * 64)
        + (64 * 32 + 32)
        + (2 * 32)
        + (32 * 1 + 1)
    )
