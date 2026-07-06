from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from src.callbacks.base import BaseLoggingCallback
from src.sampler import ODESampler


def _to_fid_float01_rgb(
    x: torch.Tensor,
    *,
    assume_neg1_to1: bool | None = None,
    quantize_to_uint8: bool = False,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"Expected (B,C,H,W), got {tuple(x.shape)}")

    if x.size(1) == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.size(1) != 3:
        raise ValueError(f"Expected C=1 or C=3, got C={x.size(1)}")

    x = x.detach()
    if assume_neg1_to1 is None:
        assume_neg1_to1 = bool(x.min() < -0.1)
    if assume_neg1_to1:
        x = (x + 1.0) / 2.0
    x = x.clamp(0.0, 1.0).to(torch.float32)
    if quantize_to_uint8:
        # Match reference evaluation behavior for generated samples.
        x = torch.floor(x * 255.0) / 255.0
    return x


def _extract_batch_images(batch: Any) -> torch.Tensor | None:
    if isinstance(batch, (tuple, list)):
        if len(batch) == 0:
            return None
        x = batch[0]
    elif isinstance(batch, dict):
        x = batch.get("x", batch.get("image"))
    else:
        x = batch

    if not torch.is_tensor(x):
        return None
    return x


class FIDCallback(BaseLoggingCallback):
    def __init__(
        self,
        every_n_epochs: int = 1,
        cfg: dict | None = None,
    ):
        super().__init__(every_n_epochs=every_n_epochs, cfg=cfg)
        self.num_examples = max(int(self.cfg["num_examples"]), 1)
        self.feature = int(self.cfg["feature"])
        self.use_fast = bool(self.cfg["use_fast"])
        self.split = str(self.cfg.get("split", "val")).lower()
        if self.split not in {"train", "val", "test"}:
            raise ValueError(f"train.fid.split must be one of: train, val, test. Got '{self.split}'.")
        self._ode_sampler: ODESampler | None = None

    # Run on all ranks so torchmetrics FID can synchronize distributed states.
    def _should_run(self, trainer) -> bool:
        if trainer.sanity_checking:
            return False
        return (trainer.current_epoch + 1) % self.every_n_epochs == 0

    @staticmethod
    def _local_target(total: int, trainer) -> int:
        world_size = max(int(getattr(trainer, "world_size", 1)), 1)
        rank = int(getattr(trainer, "global_rank", 0))
        base = int(total) // world_size
        remainder = int(total) % world_size
        return base + (1 if rank < remainder else 0)

    @staticmethod
    def _sum_seen_across_ranks(seen_local: int, device: torch.device) -> int:
        seen_tensor = torch.tensor([seen_local], device=device, dtype=torch.long)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(seen_tensor, op=dist.ReduceOp.SUM)
        return int(seen_tensor.item())

    @staticmethod
    def _ode_velocity(pl_module, t_scalar: torch.Tensor, x_state: torch.Tensor) -> torch.Tensor:
        t_batch = t_scalar.expand(x_state.size(0), *([1] * (x_state.ndim - 1)))
        vt, _ = pl_module.model.encoder.vt(x_state, t_batch.reshape(x_state.size(0)))
        return vt

    def _sampler_cfg(self, pl_module) -> dict:
        base = dict(pl_module.hparams.train_cfg["sampler"])
        fast_cfg = dict(base["fast"])
        base.pop("fast", None)
        if not self.use_fast:
            return base
        return {**base, **fast_cfg}

    def _get_ode_sampler(self, pl_module) -> ODESampler:
        if self._ode_sampler is None:
            cfg = self._sampler_cfg(pl_module)
            self._ode_sampler = ODESampler(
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
        return self._ode_sampler

    @torch.inference_mode()
    def _sample_fake(self, pl_module, x1: torch.Tensor) -> torch.Tensor:
        x1 = x1.to(pl_module.device, non_blocking=True)
        if self.use_fast:
            _, x_init = pl_module.build_eval_x0(x1, include_fast=True)
            if x_init is None:
                x_init, _ = pl_module.build_eval_x0(x1, include_fast=False)
        else:
            x_init, _ = pl_module.build_eval_x0(x1, include_fast=False)

        return self._get_ode_sampler(pl_module).sample(
            x0=x_init,
            rhs=lambda t, x: self._ode_velocity(pl_module, t, x),
            return_intermediates=False,
        )

    @staticmethod
    def _first_loader(loader):
        if callable(loader):
            return None
        if isinstance(loader, (tuple, list)):
            return loader[0] if len(loader) > 0 else None
        return loader

    def _resolve_loader(self, trainer):
        if self.split == "val":
            loader = self._first_loader(getattr(trainer, "val_dataloaders", None))
            if loader is not None:
                return loader
        elif self.split == "train":
            loader = self._first_loader(getattr(trainer, "train_dataloader", None))
            if loader is not None:
                return loader
        else:
            loader = self._first_loader(getattr(trainer, "test_dataloaders", None))
            if loader is not None:
                return loader

        datamodule = trainer.datamodule
        if datamodule is None:
            return None
        if self.split == "train":
            return self._first_loader(datamodule.train_dataloader())
        if self.split == "val":
            return self._first_loader(datamodule.val_dataloader())

        datamodule.setup("test")
        return self._first_loader(datamodule.test_dataloader())

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._should_run(trainer):
            return

        if not hasattr(pl_module, "build_eval_x0"):
            return

        loader = self._resolve_loader(trainer)
        if loader is None:
            return

        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "FIDCallback requires torchmetrics image metrics. "
                "Install with `pip install torchmetrics[image] torch-fidelity`."
            ) from exc

        with torch.no_grad():
            fid = FrechetInceptionDistance(feature=self.feature, normalize=True).to(pl_module.device)
            fid.set_dtype(torch.float64)

            local_target = self._local_target(self.num_examples, trainer)
            seen_local = 0
            for batch in loader:
                x_real = _extract_batch_images(batch)
                if x_real is None:
                    continue

                remaining = local_target - seen_local
                if remaining <= 0:
                    break

                x_real = x_real.to(pl_module.device, non_blocking=True)
                if x_real.shape[0] > remaining:
                    x_real = x_real[:remaining]
                x_fake = self._sample_fake(pl_module, x_real)
                x_fake = pl_module.decode_observations(x_fake, device=pl_module.device)

                take = int(x_real.shape[0])
                if take == 0:
                    break

                real_batch = x_real[:take]
                assume_neg1_to1 = bool(real_batch.min() < -0.1)
                fid.update(_to_fid_float01_rgb(real_batch, assume_neg1_to1=assume_neg1_to1), real=True)
                fid.update(
                    _to_fid_float01_rgb(
                        x_fake[:take],
                        assume_neg1_to1=assume_neg1_to1,
                        quantize_to_uint8=True,
                    ),
                    real=False,
                )
                seen_local += take

            seen_total = self._sum_seen_across_ranks(seen_local, pl_module.device)
            if seen_total == 0:
                return

            # Must run on all ranks when distributed.
            fid_value = float(fid.compute().detach().cpu())

        if trainer.is_global_zero:
            pl_module.log("val/fid", fid_value, on_step=False, on_epoch=True, prog_bar=True, rank_zero_only=True)
            pl_module.log("val/fid_examples", float(seen_total), on_step=False, on_epoch=True, rank_zero_only=True)
            if self.split != "val":
                pl_module.log(
                    f"val/fid_{self.split}", fid_value, on_step=False, on_epoch=True, prog_bar=False, rank_zero_only=True
                )
                pl_module.log(
                    f"val/fid_examples_{self.split}",
                    float(seen_total),
                    on_step=False,
                    on_epoch=True,
                    rank_zero_only=True,
                )
