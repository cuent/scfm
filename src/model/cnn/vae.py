from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Independent, Normal

from src.model.cnn.net import SimpleCNNVelocityNet, make_group_norm, zero_module


class LogVarHead(nn.Module):
    """Predict latent log variance from full-resolution CNN features."""

    def __init__(self, in_channels: int, z_dim: int, pool_size: int = 4, downsample_steps: int = 1):
        super().__init__()
        down_layers = []
        for _ in range(downsample_steps):
            down_layers.extend(
                [
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1),
                    nn.SiLU(),
                    make_group_norm(in_channels),
                ]
            )
        hidden = max(256, 2 * z_dim)
        self.down = nn.Sequential(*down_layers) if down_layers else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * pool_size * pool_size, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.down(h)
        h = self.pool(h)
        return self.mlp(h.flatten(1))


class DecoderResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.in_layers = nn.Sequential(
            make_group_norm(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.out_layers = nn.Sequential(
            make_group_norm(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip = (
            nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        h = self.out_layers(h)
        return h + self.skip(x)


class DecoderStack(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_res_blocks: int, dropout: float):
        super().__init__()
        blocks = [DecoderResidualBlock(in_channels, out_channels, dropout)]
        blocks.extend(DecoderResidualBlock(out_channels, out_channels, dropout) for _ in range(num_res_blocks - 1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class DecoderUpsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class CNNDecoder(nn.Module):
    """Compact convolutional decoder for z -> image."""

    def __init__(
        self,
        z_dim: int,
        out_channels: int,
        base_channels: int = 64,
        channel_mult: Sequence[int] = (1, 2, 4),
        num_res_blocks: int = 1,
        img_size: int = 28,
        logvar_const: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be >= 1.")
        if not channel_mult:
            raise ValueError("channel_mult must contain at least one level.")

        channels = [int(base_channels) * int(mult) for mult in channel_mult]
        num_upsamples = len(channels) - 1
        scale = 2**num_upsamples
        if img_size < scale or img_size % scale != 0:
            raise ValueError("img_size must be divisible by 2 ** (len(channel_mult) - 1).")

        self.z_dim = int(z_dim)
        self.out_channels = int(out_channels)
        self.img_size = int(img_size)
        self.init_size = self.img_size // scale
        self.fc = nn.Linear(self.z_dim, channels[-1] * self.init_size * self.init_size)
        self.middle = DecoderStack(channels[-1], channels[-1], num_res_blocks, dropout)

        self.upsamples = nn.ModuleList()
        self.up_stages = nn.ModuleList()
        current_channels = channels[-1]
        for next_channels in reversed(channels[:-1]):
            self.upsamples.append(DecoderUpsample(current_channels, next_channels))
            self.up_stages.append(DecoderStack(next_channels, next_channels, num_res_blocks, dropout))
            current_channels = next_channels

        self.out = nn.Sequential(
            make_group_norm(current_channels),
            nn.SiLU(),
            zero_module(nn.Conv2d(current_channels, self.out_channels, kernel_size=3, padding=1)),
        )
        self.register_buffer("logvar_const", torch.tensor(float(logvar_const)))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        batch = z.shape[0]
        h = self.fc(z).view(batch, -1, self.init_size, self.init_size)
        h = self.middle(h)
        for upsample, stage in zip(self.upsamples, self.up_stages):
            h = stage(upsample(h))
        return torch.tanh(self.out(h)), self.logvar_const, {}

    def sample(self, z: torch.Tensor) -> torch.Tensor:
        mu, _, _ = self(z)
        return mu

    def log_prob(
        self,
        x: torch.Tensor,
        *,
        mu: torch.Tensor,
        logvar: Optional[torch.Tensor] = None,
        logstd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        std = torch.exp(0.5 * self.logvar_const)
        return Independent(Normal(mu, std), 3).log_prob(x)


class EncoderVAE(nn.Module):
    """VAE endpoint head wrapped around the shared CNN velocity network."""

    def __init__(self, input_shape: Sequence[int], z_dim: int, cnn_config: dict, heads_config: dict):
        super().__init__()
        self.latent_dim = int(z_dim)
        self.C = int(input_shape[0])
        self.vt = SimpleCNNVelocityNet(**cnn_config)

        first_mult = int(cnn_config.get("channel_mult", (1,))[0])
        feature_channels = int(cnn_config.get("base_channels", 64)) * first_mult
        self.logvar_head = LogVarHead(
            in_channels=feature_channels,
            z_dim=self.latent_dim,
            pool_size=int(heads_config.get("logvar_head_p", 4)),
            downsample_steps=int(heads_config.get("logvar_downsample_steps", 1)),
        )

    def forward(self, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t1 = torch.ones(x1.shape[0], device=x1.device)
        v1, h = self.vt(x1, t1)
        mean = (x1 - v1).flatten(1)[:, : self.latent_dim]
        logvar = self.logvar_head(h).clamp(min=-6.0, max=2.0)
        return mean, logvar

    def sample(self, x: torch.Tensor, return_params: bool = False):
        mu, logvar = self(x)
        normal = Independent(Normal(mu, torch.exp(0.5 * logvar)), 1)
        z = normal.rsample()
        if return_params:
            return z, mu, logvar
        return z

    def log_prob(self, z: torch.Tensor, *, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return Independent(Normal(mu, torch.exp(0.5 * logvar)), 1).log_prob(z)
