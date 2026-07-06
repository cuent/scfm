from __future__ import annotations

import torch

from src.callbacks.base import BaseLoggingCallback
from src.eval import run_ode_logging, run_scatter_logging, run_vae_sample_logging
from src.sampler import ODESampler


class VAESampleCallback(BaseLoggingCallback):
    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._should_run(trainer):
            return

        dataset = self._resolve_dataset(trainer.datamodule)
        if dataset is None:
            return

        with torch.no_grad():
            run_vae_sample_logging(
                model=pl_module,
                dataset=dataset,
                step=int(trainer.global_step),
                cfg=self.cfg,
                device=pl_module.device,
            )


class ScatterCallback(BaseLoggingCallback):
    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._should_run(trainer):
            return

        dataset = self._resolve_dataset(trainer.datamodule)
        if dataset is None:
            return

        with torch.no_grad():
            run_scatter_logging(
                model=pl_module,
                dataset=dataset,
                step=int(trainer.global_step),
                cfg=self.cfg,
                device=pl_module.device,
            )


class ODECallback(BaseLoggingCallback):
    def __init__(
        self,
        every_n_epochs: int = 1,
        cfg: dict | None = None,
    ):
        super().__init__(every_n_epochs=every_n_epochs, cfg=cfg)
        self._ode_sampler_full: ODESampler | None = None
        self._ode_sampler_fast: ODESampler | None = None

    @staticmethod
    def _ode_velocity(pl_module, t_scalar: torch.Tensor, x_state: torch.Tensor) -> torch.Tensor:
        t_batch = t_scalar.expand(x_state.size(0), *([1] * (x_state.ndim - 1)))
        vt, _ = pl_module.model.encoder.vt(x_state, t_batch.reshape(x_state.size(0)))
        return vt

    @staticmethod
    def _sampler_cfg(pl_module, *, fast: bool = False) -> dict:
        base = dict(pl_module.hparams.train_cfg["sampler"])
        base.pop("fast", None)
        if not fast:
            return base
        fast_cfg = dict(pl_module.hparams.train_cfg["sampler"]["fast"])
        return {**base, **fast_cfg}

    def _make_ode_sampler(self, pl_module, *, fast: bool = False) -> ODESampler:
        cfg = self._sampler_cfg(pl_module, fast=fast)
        return ODESampler(
            integrator=cfg["integrator"],
            method=cfg["method"],
            steps=int(cfg["steps"]),
            edm_schedule=bool(cfg["edm_schedule"]),
            t0=float(cfg["t0"]),
            t1=float(cfg["t1"]),
            eps=float(cfg["eps"]),
            rtol=float(cfg["rtol"]),
            atol=float(cfg["atol"]),
        )

    def _get_ode_sampler(self, pl_module, *, fast: bool = False) -> ODESampler:
        if fast:
            if self._ode_sampler_fast is None:
                self._ode_sampler_fast = self._make_ode_sampler(pl_module, fast=True)
            return self._ode_sampler_fast
        if self._ode_sampler_full is None:
            self._ode_sampler_full = self._make_ode_sampler(pl_module, fast=False)
        return self._ode_sampler_full

    @torch.inference_mode()
    def _sample_ode_full(self, pl_module, x1: torch.Tensor, return_intermediates: bool = False):
        x1 = x1.to(pl_module.device)
        x0, _ = pl_module.build_eval_x0(x1, include_fast=False)
        return self._get_ode_sampler(pl_module, fast=False).sample(
            x0=x0,
            rhs=lambda t, x: self._ode_velocity(pl_module, t, x),
            return_intermediates=return_intermediates,
        )

    @torch.inference_mode()
    def _sample_ode_fast(self, pl_module, x1: torch.Tensor, return_intermediates: bool = False):
        x1 = x1.to(pl_module.device)
        _, xt = pl_module.build_eval_x0(x1, include_fast=True)
        if xt is None:
            return None
        return self._get_ode_sampler(pl_module, fast=True).sample(
            x0=xt,
            rhs=lambda t, x: self._ode_velocity(pl_module, t, x),
            return_intermediates=return_intermediates,
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._should_run(trainer):
            return

        if not hasattr(pl_module, "build_eval_x0"):
            return

        dataset = self._resolve_dataset(trainer.datamodule)
        if dataset is None:
            return

        with torch.no_grad():
            include_fast = bool(self.cfg["fast"]["enabled"])
            solver_fast = None
            if include_fast:
                solver_fast = lambda x, return_intermediates=False: self._sample_ode_fast(
                    pl_module, x, return_intermediates=return_intermediates
                )
            run_ode_logging(
                dataset=dataset,
                step=int(trainer.global_step),
                cfg=self.cfg,
                solver_ode_full=lambda x, return_intermediates=False: self._sample_ode_full(
                    pl_module, x, return_intermediates=return_intermediates
                ),
                solver_ode_fast=solver_fast,
                decode_observations=lambda x: pl_module.decode_observations(x, device=pl_module.device),
            )
