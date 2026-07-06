from __future__ import annotations

import torch


def beta_vae_regularization(
    kl_raw_per_sample: torch.Tensor,
    latent_dim: int,
    *,
    beta: float,
    kl_free_bits_per_dim: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute beta-VAE KL terms from per-sample KL values.

    Returns `(kl_loss, kl_free_bits_active_frac, latent_regularizer_loss)`.
    `kl_loss` is normalized by latent dimension to match the trainer's existing scale.
    """
    latent_dim = int(latent_dim)
    if latent_dim < 1:
        raise ValueError(f"latent_dim must be >= 1, got {latent_dim}.")

    free_bits = float(kl_free_bits_per_dim)
    if free_bits < 0.0:
        raise ValueError(f"kl_free_bits_per_dim must be >= 0.0, got {free_bits}.")

    kl_floor = free_bits * latent_dim
    if free_bits > 0.0:
        kl_per_sample = torch.clamp(kl_raw_per_sample, min=kl_floor)
        kl_floor_active_frac = (kl_raw_per_sample < kl_floor).to(dtype=kl_raw_per_sample.dtype).mean()
    else:
        kl_per_sample = kl_raw_per_sample
        kl_floor_active_frac = torch.zeros(
            (),
            device=kl_raw_per_sample.device,
            dtype=kl_raw_per_sample.dtype,
        )

    kl_loss = (kl_per_sample / latent_dim).mean()
    latent_regularizer_loss = float(beta) * kl_loss
    return kl_loss, kl_floor_active_frac, latent_regularizer_loss


class BetaVAELoss(torch.nn.Module):
    def __init__(self, beta: float, kl_free_bits_per_dim: float = 0.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.kl_free_bits_per_dim = float(kl_free_bits_per_dim)

    def forward(self, kl_raw_per_sample: torch.Tensor, latent_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return beta_vae_regularization(
            kl_raw_per_sample,
            latent_dim,
            beta=self.beta,
            kl_free_bits_per_dim=self.kl_free_bits_per_dim,
        )
