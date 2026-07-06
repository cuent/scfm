from __future__ import annotations

from typing import Any

from src.model.prior.distributions import GMM, Gaussian


def build_prior(name, latent_dim, prior_cfg: dict[str, Any] | None = None):
    prior_cfg = dict(prior_cfg or {})

    if name == "gaussian":
        return Gaussian(latent_dim)
    if name == "gmm":
        n_components = int(prior_cfg["n_components"])
        if n_components < 1:
            raise ValueError(f"model.prior.n_components must be >= 1 when model.name='gmm', got {n_components}.")
        return GMM(latent_dim, n_components=n_components)
    raise ValueError(f"Unsupported prior '{name}'. Expected one of: gaussian, gmm")
