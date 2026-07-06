import torch
import torch.nn as nn

from torch.distributions import Independent, Normal, Categorical


class StandardGaussian(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.z_dim = z_dim

    def sample(self, batch_size: int, device: torch.device | None = None):
        """
        Sample z ~ N(0, I) with batch size B.
        """
        return torch.randn(batch_size, self.z_dim, device=device)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """
        log p(z) for standard Gaussian prior N(0, I)
        z : (..., z_dim)
        returns: (...,)
        """
        # (z^2 + log(2i))
        log2pi = torch.log(2 * torch.pi, device=z.device)
        return -0.5 * (z.pow(2) + log2pi).sum(dim=-1)

    def kl_q_to_prior(self, q_mu: torch.Tensor, q_logvar: torch.Tensor) -> torch.Tensor:
        """
        KL = KL(q_phi(z|x) || p_psi (z)) = - E_q [log p(z)] + E_q [log q(z|x)]

                returns: KL per sample, shape (B,)
        """
        kl_loss = -0.5 * torch.sum(1 + q_logvar - q_mu**2 - q_logvar.exp(), dim=1)
        return kl_loss


class Gaussian(nn.Module):
    """
    Learnable diagonal Gaussian prior:
        p_psi(z) = N(m_psi, diag(exp(logvar_psi))).
    """

    def __init__(self, z_dim: int):
        super().__init__()
        self.z_dim = z_dim

        self.prior_mean = nn.Parameter(torch.zeros(z_dim))
        self.prior_logvar = nn.Parameter(torch.zeros(z_dim))  # log sigma^2

    @property
    def prior_var(self):
        return self.prior_logvar.exp()

    @property
    def prior_std(self):
        return torch.exp(0.5 * self.prior_logvar)

    def sample(self, batch_size: int, device: torch.device | None = None):
        """
        Sample z ~ N(m, diag(exp(logvar))) with batch size B.
        """
        if device is None:
            device = self.prior_mean.device
        eps = torch.randn(batch_size, self.z_dim, device=device)
        # print(f"p(z) mu={self.prior_mean.mean().detach().cpu().item()} " f"logvar={self.prior_logvar.mean().detach().cpu().item()} ")
        return self.prior_mean + eps * self.prior_std  # (B, z_dim)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """
        log p(z) under the current prior.
        z: (B, z_dim)
        returns: (B,)
        """
        mean = self.prior_mean  # (z_dim,)
        std = self.prior_std  # (z_dim,)
        dist = Independent(Normal(mean, std), 1)
        return dist.log_prob(z)

    def kl_q_to_prior(self, q_mu: torch.Tensor, q_logvar: torch.Tensor, _: int) -> torch.Tensor:
        """
        KL(q_phi(z|x) || p_psi(z)) for diagonal Gaussians.

        q_phi(z|x) = N(q_mu, diag(exp(q_logvar)))
        p_psi(z)   = N(prior_mean, diag(exp(prior_logvar)))

        q_mu, q_logvar: (B, z_dim)
        returns: KL per sample, shape (B,)
        """
        var_q = q_logvar.exp()  # (B, z_dim)
        var_p = self.prior_var  # (z_dim,)

        logvar_p = self.prior_logvar  # (z_dim,)

        logvar_diff = logvar_p - q_logvar  # (B, z_dim), broadcasts
        ratio_var = var_q / var_p  # (B, z_dim)
        mean_diff2 = (q_mu - self.prior_mean) ** 2  # (B, z_dim)

        # KL = 0.5 * Σ_j [ log σ_ψ^2 - log σ_φ^2 - 1 + σ_φ^2 / σ_ψ^2 + (μ_φ - m_ψ)^2 / σ_ψ^2 ]
        kl_per_dim = logvar_diff - 1.0 + ratio_var + mean_diff2 / var_p
        return 0.5 * kl_per_dim.sum(dim=-1)  # (B,)


class GMM(nn.Module):
    """
    Learnable Gaussian Mixture prior:
        p_psi(z) = sum_k pi_k N(z | mu_k, diag(exp(logvar_k)))

    with:
        - mixture logits (unnormalized log pi_k)
        - component means mu_k: (K, z_dim)
        - component log-variances logvar_k: (K, z_dim)
    """

    def __init__(self, z_dim: int, n_components: int = 10, init_std: float = 0.1):
        super().__init__()
        self.z_dim = z_dim
        self.n_components = n_components

        # Mixture weights (logits)
        self.logits = nn.Parameter(torch.zeros(n_components))

        # Component means and log-variances
        self.means = nn.Parameter(torch.randn(n_components, z_dim) * init_std)
        self.logvars = nn.Parameter(torch.zeros(n_components, z_dim))  # log sigma_k^2

    @property
    def probs(self):
        # mixture weights \pi_k
        return self.logits.softmax(dim=0)

    def _component_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute log N(z | mu_k, Sigma_k) for each component k.

        z:  (..., z_dim)
        returns: (..., K)  log_probs[k] = log N_k(z)
        """
        # z: (..., 1, z_dim)
        *batch_shape, D = z.shape
        assert D == self.z_dim

        z_expanded = z.reshape(-1, D).unsqueeze(1)  # (N, 1, z_dim)
        mean = self.means.unsqueeze(0)  # (1, K, z_dim)
        logvar = self.logvars.unsqueeze(0)  # (1, K, z_dim)
        var = logvar.exp()

        # log N(z | μ, Σ) for diagonal cov
        # = -0.5 * [ Σ_j ( (z_j - μ_j)^2 / σ_j^2 + log(2π) + log σ_j^2 ) ]
        log2pi = torch.log(torch.tensor(2.0 * torch.pi, device=z.device))

        diff2 = (z_expanded - mean) ** 2  # (N, K, z_dim)
        term = diff2 / var + logvar + log2pi  # (N, K, z_dim)
        log_prob = -0.5 * term.sum(dim=-1)  # (N, K)

        return log_prob.view(*batch_shape, self.n_components)  # (..., K)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """
        log p_psi(z) for mixture prior.

        z: (B, z_dim)
        returns: (B,)
        """
        # log p(z) = log \sum_k \pi_k N_k(z)
        log_p_z_given_k = self._component_log_prob(z)  # (..., K)
        log_pi = self.logits.log_softmax(dim=0)  # (K,)

        log_weighted = log_p_z_given_k + log_pi.view(*((1,) * (log_p_z_given_k.ndim - 1)), -1)  # (..., K)
        log_pz = torch.logsumexp(log_weighted, dim=-1)  # (...,)
        return log_pz

    def sample(self, batch_size: int, device: torch.device | None = None):
        """
        Sample z ~ sum_k pi_k N(mu_k, diag(exp(logvar_k))) with batch size B.
        """
        if device is None:
            device = self.means.device

        # Sample mixture components
        pi = self.probs
        cat = Categorical(pi)
        # indices: (B,)
        k = cat.sample((batch_size,))

        # Gather component parameters for chosen k
        means = self.means[k]  # (B, z_dim)
        logvars = self.logvars[k]  # (B, z_dim)
        std = torch.exp(0.5 * logvars)

        eps = torch.randn(batch_size, self.z_dim, device=device)
        z = means + eps * std

        # print(
        #    f"p(z) (GMM) mean|π={means.mean().detach().cpu().item()} "
        #    f"logvar|π={logvars.mean().detach().cpu().item()} "
        # )
        return z

    def kl_q_to_prior(
        self,
        q_mu: torch.Tensor,
        q_logvar: torch.Tensor,
        num_mc_samples: int = 1,
    ) -> torch.Tensor:
        """
        KL(q_phi(z|x) || p_psi(z)) where p_psi is a GMM.

        KL ≈ E_{z ~ q_phi(z|x)}[ log q_phi(z|x) - log p_psi(z) ].

        q_mu, q_logvar: (B, z_dim)
        returns: KL per sample, shape (B,)
        """
        B, D = q_mu.shape
        std_q = torch.exp(0.5 * q_logvar)

        # Distribution for q(z|x)
        q_dist = Independent(Normal(q_mu, std_q), 1)

        # MC samples: (S, B, D)
        z = q_dist.rsample((num_mc_samples,))
        log_qz = q_dist.log_prob(z)  # (S, B)
        log_pz = self.log_prob(z)  # (S, B)

        return (log_qz - log_pz).mean(dim=0)  # (B,)

    def component_posterior(self, z: torch.Tensor):
        """
        log_joint: (B, K)  = log pi_k + log N_k(z)
        resp:      (B, K)  = softmax(log_joint)
        k_hat:     (B,)    = argmax_k log_joint
        """
        log_N = self._component_log_prob(z)  # (B, K)
        log_pi = self.logits.log_softmax(dim=0)  # (K,)
        log_joint = log_N + log_pi.unsqueeze(0)  # (B, K)
        resp = torch.softmax(log_joint, dim=-1)  # (B, K)
        k_hat = log_joint.argmax(dim=-1)  # (B,)
        return log_joint, resp, k_hat

    # -----------------------------
    # VaDE-style helpers
    # -----------------------------

    @staticmethod
    def _rsample_diag_gaussian(mu: torch.Tensor, logvar: torch.Tensor, num_samples: int):
        """
        mu, logvar: (B, D)
        returns z: (S, B, D)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn((num_samples,) + mu.shape, device=mu.device, dtype=mu.dtype)
        return mu.unsqueeze(0) + eps * std.unsqueeze(0)

    def responsibilities_vade(
        self,
        q_mu: torch.Tensor,
        q_logvar: torch.Tensor | None = None,
        *,
        num_mc_samples: int = 1,
        use_mean: bool = False,
    ) -> torch.Tensor:
        """
        Compute VaDE responsibilities gamma = q(c|x).

        If use_mean=True:
            gamma = softmax( log pi_k + log N_k(q_mu) )
        Else:
            sample z ~ q(z|x) (requires q_logvar) and average responsibilities over samples:
            gamma = (1/S) sum_s softmax( log pi_k + log N_k(z_s) )

        returns gamma: (B, K)
        """
        if use_mean:
            _, gamma, _ = self.component_posterior(q_mu)  # treat z = mu
            return gamma

        if q_logvar is None:
            raise ValueError("q_logvar is required when use_mean=False")

        z = self._rsample_diag_gaussian(q_mu, q_logvar, num_mc_samples)  # (S,B,D)
        # compute log_joint for each sample
        log_N = self._component_log_prob(z)  # (S,B,K)
        log_pi = self.logits.log_softmax(dim=0)  # (K,)
        log_joint = log_N + log_pi.view(1, 1, -1)  # (S,B,K)
        gamma_s = torch.softmax(log_joint, dim=-1)  # (S,B,K)
        gamma = gamma_s.mean(dim=0)  # (B,K)
        return gamma

    def kl_q_to_prior_vade(
        self,
        q_mu: torch.Tensor,
        q_logvar: torch.Tensor,
        num_mc_samples_for_gamma: int = 1,
        *,
        use_mean_for_gamma: bool = False,
        eps: float = 1e-9,
    ) -> torch.Tensor:
        """
        VaDE-style KL term per datapoint:

            KL_vade = sum_k gamma_k * KL( q(z|x) || p(z|c=k) ) + KL(gamma || pi)

        where:
          q(z|x) = N(q_mu, diag(exp(q_logvar)))
          p(z|c=k)=N(mu_k, diag(exp(logvar_k)))
          pi = softmax(logits)

        returns: (B,)
        """
        B, D = q_mu.shape
        K = self.n_components
        assert D == self.z_dim

        gamma = self.responsibilities_vade(
            q_mu,
            q_logvar,
            num_mc_samples=num_mc_samples_for_gamma,
            use_mean=use_mean_for_gamma,
        )  # (B,K)

        # KL(q || p_k) for diagonal Gaussians, analytic:
        # 0.5 * sum_d [ log(var_k/var_q) + (var_q + (mu_q-mu_k)^2)/var_k - 1 ]
        var_q = q_logvar.exp().unsqueeze(1)  # (B,1,D)
        mu_q = q_mu.unsqueeze(1)  # (B,1,D)

        mu_k = self.means.unsqueeze(0)  # (1,K,D)
        logvar_k = self.logvars.unsqueeze(0)  # (1,K,D)
        var_k = logvar_k.exp()

        kl_q_pk = 0.5 * (
            (logvar_k - q_logvar.unsqueeze(1)) + (var_q + (mu_q - mu_k) ** 2) / var_k - 1.0  # log(var_k/var_q)
        ).sum(
            dim=-1
        )  # (B,K)

        # Weighted expected KL to components
        exp_kl = (gamma * kl_q_pk).sum(dim=-1)  # (B,)

        # Discrete KL: KL(gamma || pi)
        pi = self.probs.unsqueeze(0)  # (1,K)
        kl_disc = (gamma * (torch.log(gamma + eps) - torch.log(pi + eps))).sum(dim=-1)  # (B,)

        return exp_kl + kl_disc

    @torch.no_grad()
    def predict_cluster_vade(
        self,
        q_mu: torch.Tensor,
        q_logvar: torch.Tensor | None = None,
        *,
        num_mc_samples: int = 8,
        use_mean: bool = True,
    ) -> torch.Tensor:
        """
        Predict cluster index using VaDE responsibilities.
        If use_mean=True: based on z = q_mu
        Else: average over samples from q(z|x)

        returns: (B,) long
        """
        if use_mean:
            _, _, k_hat = self.component_posterior(q_mu)
            return k_hat

        if q_logvar is None:
            raise ValueError("q_logvar is required when use_mean=False")

        gamma = self.responsibilities_vade(q_mu, q_logvar, num_mc_samples=num_mc_samples, use_mean=False)  # (B,K)
        return gamma.argmax(dim=-1)
