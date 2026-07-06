from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(32, int(channels))
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half, 1)
    )
    args = timesteps.reshape(-1).float()[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


def zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_layers = nn.Sequential(
            make_group_norm(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.time_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels),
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

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        h = h + self.time_layers(time_embed)[:, :, None, None]
        h = self.out_layers(h)
        return h + self.skip(x)


class ResidualStack(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        num_res_blocks: int,
        dropout: float,
    ):
        super().__init__()
        blocks = [ResidualBlock(in_channels, out_channels, time_embed_dim, dropout)]
        blocks.extend(
            ResidualBlock(out_channels, out_channels, time_embed_dim, dropout) for _ in range(num_res_blocks - 1)
        )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, time_embed)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.conv(x)


class SimpleCNNVelocityNet(nn.Module):
    """Small time-conditioned CNN for Interflow velocity fields."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int = 64,
        channel_mult: Sequence[int] = (1, 2, 4),
        num_res_blocks: int = 2,
        time_embed_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be >= 1.")
        if not channel_mult:
            raise ValueError("channel_mult must contain at least one level.")

        self.base_channels = int(base_channels)
        self.channel_mult = tuple(int(mult) for mult in channel_mult)
        channels = [self.base_channels * mult for mult in self.channel_mult]
        self.time_embed_dim = int(time_embed_dim or 4 * self.base_channels)

        self.time_embed = nn.Sequential(
            nn.Linear(self.base_channels, self.time_embed_dim),
            nn.SiLU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
        )
        self.stem = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current_channels = channels[0]
        for level, level_channels in enumerate(channels):
            self.down_stages.append(
                ResidualStack(
                    current_channels,
                    level_channels,
                    self.time_embed_dim,
                    num_res_blocks,
                    dropout,
                )
            )
            current_channels = level_channels
            if level < len(channels) - 1:
                next_channels = channels[level + 1]
                self.downsamples.append(Downsample(current_channels, next_channels))
                current_channels = next_channels

        self.middle = ResidualStack(
            current_channels,
            current_channels,
            self.time_embed_dim,
            num_res_blocks,
            dropout,
        )

        self.upsamples = nn.ModuleList()
        self.up_stages = nn.ModuleList()
        for level in reversed(range(len(channels) - 1)):
            skip_channels = channels[level]
            self.upsamples.append(Upsample(current_channels, skip_channels))
            self.up_stages.append(
                ResidualStack(
                    2 * skip_channels,
                    skip_channels,
                    self.time_embed_dim,
                    num_res_blocks,
                    dropout,
                )
            )
            current_channels = skip_channels

        self.out = nn.Sequential(
            make_group_norm(current_channels),
            nn.SiLU(),
            zero_module(nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)),
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        time_embed = timestep_embedding(timesteps, self.base_channels).to(x)
        time_embed = self.time_embed(time_embed)

        h = self.stem(x)
        skips = []
        for level, stage in enumerate(self.down_stages):
            h = stage(h, time_embed)
            skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)

        h = self.middle(h, time_embed)
        for upsample, stage, skip in zip(self.upsamples, self.up_stages, reversed(skips[:-1])):
            h = upsample(h, skip.shape[-2:])
            h = stage(torch.cat([h, skip], dim=1), time_embed)

        features = h.type(x.dtype)
        return self.out(features), features
