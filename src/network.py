from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    """Simple MLP Q-network for low-dimensional state spaces (like LunarLander).

    Input:  state vector (shape: [batch, state_dim])
    Output: Q-values for each discrete action (shape: [batch, action_dim])
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims

        self.net = nn.Sequential(
            nn.Linear(state_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, action_dim),
        )

        # A common default initialization works well; PyTorch sets reasonable defaults.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
