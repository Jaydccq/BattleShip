"""DRQN (Deep Recurrent Q-Network) with dueling architecture for Battleship.

Architecture:
    Input: (batch, seq_len, 11, 20, 10)
      -> CNN encoder (per-timestep): conv layers -> flatten -> 256-dim features
      -> GRU: 256 input -> 256 hidden
      -> Dueling Q-head:
          - Value stream: Linear(256, 128) -> ReLU -> Linear(128, 1)
          - Advantage stream: Linear(256, 128) -> ReLU -> Linear(128, 400)
          - Q = V + (A - mean(A))
    Output: (batch, seq_len, 400) Q-values

The CNN encoder mirrors the BattleshipCNN from training/policy.py:
    Conv2d(11, 32, 3, pad=1) -> ReLU -> 2x ResBlock(32) -> Conv2d(32, 8, 1) -> ReLU
    -> Flatten -> Linear(1600, 256) -> ReLU
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Residual block matching the existing BattleshipCNN architecture."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x) + x, inplace=True)


class CNNEncoder(nn.Module):
    """Per-timestep CNN encoder that replicates BattleshipCNN conv layers.

    Input:  (batch, 11, 20, 10)
    Output: (batch, 256)
    """

    def __init__(self, n_channels: int = 11, h: int = 20, w: int = 10,
                 features_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(32),
            ResBlock(32),
            nn.Conv2d(32, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),  # -> 8 * 20 * 10 = 1600
        )
        flat_dim = 8 * h * w  # 1600

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class DuelingHead(nn.Module):
    """Dueling Q-value head: V(s) + A(s,a) - mean(A).

    Input:  (batch, hidden_dim)
    Output: (batch, n_actions)
    """

    def __init__(self, hidden_dim: int = 256, n_actions: int = 400):
        super().__init__()
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value_stream(x)          # (batch, 1)
        advantage = self.advantage_stream(x)  # (batch, n_actions)
        # Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q


class DRQN(nn.Module):
    """Deep Recurrent Q-Network with CNN encoder, GRU, and dueling head.

    Forward signature:
        obs_seq: (batch, seq_len, C, H, W)  — observation sequence
        hidden:  (1, batch, hidden_dim) or None — GRU hidden state

    Returns:
        q_values:   (batch, seq_len, n_actions)
        new_hidden: (1, batch, hidden_dim)
    """

    def __init__(
        self,
        n_channels: int = 11,
        board_h: int = 20,
        board_w: int = 10,
        features_dim: int = 256,
        hidden_dim: int = 256,
        n_actions: int = 400,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_actions = n_actions

        self.encoder = CNNEncoder(
            n_channels=n_channels, h=board_h, w=board_w,
            features_dim=features_dim,
        )
        self.gru = nn.GRU(
            input_size=features_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = DuelingHead(hidden_dim=hidden_dim, n_actions=n_actions)

    def forward(
        self,
        obs_seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the full DRQN.

        Args:
            obs_seq: (batch, seq_len, C, H, W) float tensor
            hidden:  (1, batch, hidden_dim) float tensor, or None for zeros

        Returns:
            q_values:   (batch, seq_len, n_actions) Q-value predictions
            new_hidden: (1, batch, hidden_dim) updated GRU state
        """
        batch, seq_len, C, H, W = obs_seq.shape

        if hidden is None:
            hidden = self.get_initial_hidden(batch, device=obs_seq.device)

        # Encode each timestep through the CNN
        # Reshape to (batch * seq_len, C, H, W) for batched CNN forward
        flat_obs = obs_seq.reshape(batch * seq_len, C, H, W)
        flat_features = self.encoder(flat_obs)  # (batch * seq_len, features_dim)
        features = flat_features.reshape(batch, seq_len, -1)  # (batch, seq_len, features_dim)

        # GRU over the sequence
        gru_out, new_hidden = self.gru(features, hidden)  # (batch, seq_len, hidden_dim)

        # Dueling Q-head on each timestep
        flat_gru = gru_out.reshape(batch * seq_len, -1)
        flat_q = self.head(flat_gru)  # (batch * seq_len, n_actions)
        q_values = flat_q.reshape(batch, seq_len, self.n_actions)

        return q_values, new_hidden

    def get_initial_hidden(
        self, batch_size: int, device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return zero-initialized GRU hidden state: (1, batch, hidden_dim)."""
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)


def masked_q_values(
    q: torch.Tensor,
    mask: torch.Tensor,
    fill: float = -1e9,
) -> torch.Tensor:
    """Apply action mask to Q-values, setting illegal actions to `fill`.

    Args:
        q:    (..., n_actions) Q-values
        mask: (..., n_actions) bool mask, True = legal
        fill: value to assign to illegal actions

    Returns:
        Masked Q-values with the same shape as q.
    """
    return q.masked_fill(~mask, fill)


def select_action_masked(
    q: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Greedy action selection with masking.

    Args:
        q:    (batch, n_actions) Q-values
        mask: (batch, n_actions) bool mask, True = legal

    Returns:
        (batch,) int64 tensor of selected actions
    """
    masked = masked_q_values(q, mask)
    return masked.argmax(dim=-1)
