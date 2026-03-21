from __future__ import annotations

import torch.nn as nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return nn.functional.relu(self.block(x) + x, inplace=True)


class BattleshipCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]
        h, w = observation_space.shape[1], observation_space.shape[2]

        self.conv = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(32),
            ResBlock(32),
            nn.Conv2d(32, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        flat_dim = 8 * h * w

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations):
        return self.fc(self.conv(observations))


def make_cnn_policy_kwargs(features_dim: int = 256) -> dict:
    return {
        "features_extractor_class": BattleshipCNN,
        "features_extractor_kwargs": {"features_dim": features_dim},
        "normalize_images": False,
        "net_arch": dict(pi=[128, 64], vf=[128, 64]),
    }
