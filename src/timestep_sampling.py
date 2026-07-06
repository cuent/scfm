from __future__ import annotations

import torch


def _validate_t_eps(t_eps: float) -> None:
    if not (0.0 <= float(t_eps) < 0.5):
        raise ValueError(f"t_eps must be in [0.0, 0.5), got {t_eps}.")


def skewed_timestep_sample(num_samples: int, device: torch.device, t_eps: float) -> torch.Tensor:
    _validate_t_eps(t_eps)
    p_mean = -1.2
    p_std = 1.2
    rnd_normal = torch.randn((num_samples,), device=device)
    sigma = (rnd_normal * p_std + p_mean).exp()
    time = 1 / (1 + sigma)
    # Match the benchmark image example edge behavior:
    # clip only the lower bound to avoid near-zero times, keep max at 1.0.
    time = torch.clip(time, min=t_eps, max=1.0)
    return time


def sample_timesteps(num_samples: int, device: torch.device, skewed_timesteps: bool, t_eps: float) -> torch.Tensor:
    _validate_t_eps(t_eps)
    if skewed_timesteps:
        return skewed_timestep_sample(num_samples=num_samples, device=device, t_eps=t_eps)
    if t_eps == 0.0:
        return torch.rand((num_samples,), device=device)
    return torch.rand((num_samples,), device=device) * (1.0 - 2.0 * t_eps) + t_eps
