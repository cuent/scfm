from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

from src.model.backbone_cfg import get_cnn_decoder_config, get_cnn_encoder_config
from src.model.cnn.vae import CNNDecoder, EncoderVAE
from src.model.prior import build_prior
from src.timestep_sampling import sample_timesteps


class InterflowVAE(nn.Module):
    def __init__(
        self,
        input_shape,
        model_cfg: dict,
        use_vae: bool = True,
        skewed_timesteps: bool = False,
        t_eps: float = 0.0,
        vae_t1_eps: float = 0.0,
    ):
        super().__init__()
        self.use_vae = bool(use_vae)
        self.skewed_timesteps = bool(skewed_timesteps)
        self.t_eps = float(t_eps)
        self.vae_t1_eps = float(vae_t1_eps)

        cnn_encoder_cfg, cnn_heads_cfg = get_cnn_encoder_config(model_cfg)
        self.encoder = EncoderVAE(
            input_shape=input_shape,
            z_dim=model_cfg["latent_dim"],
            cnn_config=cnn_encoder_cfg,
            heads_config=cnn_heads_cfg,
        )
        self.zdim = int(model_cfg["latent_dim"])

        if self.use_vae:
            self.prior = build_prior(model_cfg["name"], self.zdim, prior_cfg=model_cfg["prior"])
            self.decoder = CNNDecoder(z_dim=self.zdim, **get_cnn_decoder_config(model_cfg))

    def _latent_stats_from_x(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        t1 = torch.full((batch,), 1.0 - self.vae_t1_eps, device=x.device)
        v1, h = self.encoder.vt(x, t1)
        mu_x0_flat = (x - v1).view(batch, -1)
        mu_z = mu_x0_flat[:, : self.zdim]
        mu_eps = mu_x0_flat[:, self.zdim :]
        logvar = self.encoder.logvar_head(h).clamp(min=-6.0, max=2.0)
        return mu_z, logvar, mu_eps

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu_z, logvar, _ = self._latent_stats_from_x(x)
        return mu_z, logvar

    def sample_latent(self, x: torch.Tensor, return_params: bool = False):
        mu, logvar = self.encode(x)
        normal = Independent(Normal(mu, torch.exp(0.5 * logvar)), 1)
        z = normal.rsample()
        if return_params:
            return z, mu, logvar
        return z

    def forward(self, x: torch.Tensor):
        if not self.use_vae:
            raise RuntimeError("InterflowVAE.forward requires use_vae=True")

        batch, channels, height, width = x.shape
        mu_z, logvar, mu_eps = self._latent_stats_from_x(x)

        normal = Independent(Normal(mu_z, torch.exp(0.5 * logvar)), 1)
        z = normal.rsample()
        mu_dec, _, _ = self.decoder(z)

        t = sample_timesteps(
            num_samples=batch,
            device=x.device,
            skewed_timesteps=self.skewed_timesteps,
            t_eps=self.t_eps,
        )
        x0 = torch.randn(batch, channels, height, width, device=x.device, dtype=x.dtype)
        x0_flat = x0.view(batch, -1)
        x0_flat[:, : self.zdim] = z
        x0_sg = x0_flat.view(batch, channels, height, width).detach()

        t_view = t.view(-1, *([1] * (x.ndim - 1)))
        xt = (1.0 - t_view) * x0_sg + t_view * x
        v_pred, _ = self.encoder.vt(xt, t)
        v_target = x - x0_sg
        return v_pred, v_target, mu_dec, mu_z, logvar, mu_eps, z

    @torch.no_grad()
    def transform(self, X, device=None):
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X.astype(np.float32))
        X = X.to(device)
        self.encoder.eval()
        mu, _ = self.encode(X)
        return mu.cpu().numpy()

    @torch.no_grad()
    def reconstruct(self, X, device=None):
        if not self.use_vae:
            raise RuntimeError("reconstruct requires decoder (use_vae=True)")
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X.astype(np.float32))
        X = X.to(device)
        self.encoder.eval()
        self.decoder.eval()
        z = self.sample_latent(X)
        return self.generate(z_mu=z)

    @torch.no_grad()
    def generate(self, z_mu=None, n: int = 1, device=None):
        if not self.use_vae:
            raise RuntimeError("generate requires decoder/prior (use_vae=True)")
        self.decoder.eval()
        if z_mu is None:
            self.prior.eval()
            z = self.prior.sample(n, device=device)
        elif isinstance(z_mu, np.ndarray):
            z = torch.tensor(z_mu, dtype=torch.float32, device=device)
        else:
            z = z_mu.to(device)
        return self.decoder.sample(z).cpu().numpy()
