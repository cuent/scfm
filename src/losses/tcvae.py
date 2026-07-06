from __future__ import annotations

import math

import torch


def gaussian_log_density(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Return log N(z | mu, diag(exp(logvar))) per latent dimension."""
    log2pi = math.log(2.0 * math.pi)
    return -0.5 * (log2pi + logvar + (z - mu).pow(2) / logvar.exp())


def log_importance_weight_matrix(
    batch_size: int,
    dataset_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Minibatch-weighted importance matrix from the beta-TCVAE estimator.

    When the split is smaller than the current batch, clamp to the batch size so the
    diagonal weight stays valid.
    """
    batch_size = int(batch_size)
    dataset_size = max(int(dataset_size), batch_size)

    weights = torch.full((batch_size, batch_size), 1.0 / (dataset_size * batch_size), device=device, dtype=dtype)
    diag = (dataset_size - batch_size + 1.0) / (dataset_size * batch_size)
    weights.view(-1)[:: batch_size + 1] = diag
    return weights.log()


def beta_tcvae_decomposition(
    z: torch.Tensor,
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    prior,
    dataset_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Estimate the beta-TCVAE KL decomposition terms per sample.

    Returns `(mi, tc, dw_kl)` with shape `(B,)` each.
    """
    batch_size, latent_dim = z.shape
    del latent_dim

    log_q_z_condx = gaussian_log_density(z, q_mu, q_logvar).sum(dim=-1)

    z_i = z.view(batch_size, 1, -1)
    mu_j = q_mu.view(1, batch_size, -1)
    logvar_j = q_logvar.view(1, batch_size, -1)
    log_q_z_i_given_x_j_per_dim = gaussian_log_density(z_i, mu_j, logvar_j)
    log_q_z_i_given_x_j = log_q_z_i_given_x_j_per_dim.sum(dim=-1)

    log_iw = log_importance_weight_matrix(
        batch_size,
        dataset_size,
        device=z.device,
        dtype=z.dtype,
    )
    log_q_z = torch.logsumexp(log_iw + log_q_z_i_given_x_j, dim=1)
    log_q_z_prod = torch.logsumexp(log_iw.unsqueeze(-1) + log_q_z_i_given_x_j_per_dim, dim=1).sum(dim=-1)
    log_p_z = prior.log_prob(z)

    mi = log_q_z_condx - log_q_z
    tc = log_q_z - log_q_z_prod
    dw_kl = log_q_z_prod - log_p_z
    return mi, tc, dw_kl
