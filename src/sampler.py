from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch


def get_time_discretization(nfes: int, rho: float = 7.0, device: torch.device | None = None) -> torch.Tensor:
    # EDM schedule from Karras et al. (2022), mapped to t in [0, 1].
    if nfes < 2:
        return torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)

    step_indices = torch.arange(nfes, dtype=torch.float64, device=device)
    sigma_min = 0.002
    sigma_max = 80.0
    sigma_vec = (
        sigma_max ** (1 / rho)
        + step_indices / (nfes - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    sigma_vec = torch.cat([sigma_vec, torch.zeros_like(sigma_vec[:1])])
    time_vec = (sigma_vec / (1 + sigma_vec)).squeeze()
    t_samples = 1.0 - torch.clip(time_vec, min=0.0, max=1.0)
    return t_samples


class ODESampler:
    def __init__(
        self,
        *,
        integrator: Literal["torchdiffeq"] = "torchdiffeq",
        steps: int = 50,
        edm_schedule: bool = False,
        t0: float = 0.0,
        t1: float = 1.0,
        eps: float = 1e-3,
        rtol: float = 1e-5,
        atol: float = 1e-5,
        method: str | None = None,
    ):
        self.integrator = integrator
        self.steps = int(steps)
        self.edm_schedule = bool(edm_schedule)
        self.t0 = float(t0)
        self.t1 = float(t1)
        self.eps = float(eps)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.method = method

    def _time_grid(self, device: torch.device) -> torch.Tensor:
        t_start = max(self.t0 + self.eps, 0.0)
        if not self.edm_schedule:
            return torch.linspace(t_start, self.t1, self.steps, device=device)

        # Match the reference image-example behavior:
        # use the EDM discretization directly instead of remapping it to [t0+eps, t1].
        return get_time_discretization(nfes=self.steps, device=device)

    @staticmethod
    def _odeint(
        *,
        rhs: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x0: torch.Tensor,
        time_grid: torch.Tensor,
        integrator: Literal["torchdiffeq"],
        rtol: float,
        atol: float,
        method: str | None,
    ) -> torch.Tensor:
        if integrator != "torchdiffeq":
            raise ValueError(f"Unknown integrator '{integrator}'. Use 'torchdiffeq'.")

        try:
            from torchdiffeq import odeint
        except Exception as exc:  # pragma: no cover
            raise ImportError("torchdiffeq is required. Install with `pip install torchdiffeq`.") from exc

        return odeint(
            rhs,
            x0,
            time_grid,
            rtol=rtol,
            atol=atol,
            method=method,
        )

    @torch.inference_mode()
    def sample(
        self,
        *,
        x0: torch.Tensor,
        rhs: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        return_intermediates: bool = False,
    ) -> torch.Tensor:
        traj = self._odeint(
            rhs=rhs,
            x0=x0,
            time_grid=self._time_grid(device=x0.device),
            integrator=self.integrator,
            rtol=self.rtol,
            atol=self.atol,
            method=self.method,
        )
        return traj if return_intermediates else traj[-1]
