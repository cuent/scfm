from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.callbacks import Callback


class EMAWeightWarmUp(Callback):
    """EMA callback with warmup-capped decay: min(decay, (1+u)/(10+u))."""

    def __init__(self, decay: float = 0.999, update_starting_at_step: int = 0, use_buffers: bool = True):
        super().__init__()
        self.decay = float(decay)
        self.update_starting_at_step = int(update_starting_at_step)
        self.use_buffers = bool(use_buffers)

        self._num_updates = 0
        self._last_global_step = -1
        self._ema_applied = False
        self._ema_params: list[torch.Tensor] | None = None
        self._ema_buffers: list[torch.Tensor] | None = None
        self._backup_params: list[torch.Tensor] | None = None
        self._backup_buffers: list[torch.Tensor] | None = None
        self._loaded_state: dict[str, Any] | None = None

    @staticmethod
    def _params(module: torch.nn.Module) -> list[torch.nn.Parameter]:
        return [p for p in module.parameters() if p.requires_grad]

    @staticmethod
    def _buffers(module: torch.nn.Module) -> list[torch.Tensor]:
        return list(module.buffers())

    def _init_ema_from_model(self, pl_module: torch.nn.Module) -> None:
        self._ema_params = [p.detach().clone() for p in self._params(pl_module)]
        if self.use_buffers:
            self._ema_buffers = [b.detach().clone() for b in self._buffers(pl_module)]
        else:
            self._ema_buffers = None

    def _restore_loaded_state(self, pl_module: torch.nn.Module) -> bool:
        if self._loaded_state is None:
            return False

        params = self._params(pl_module)
        loaded_params = self._loaded_state.get("ema_params")
        if loaded_params is None or len(loaded_params) != len(params):
            return False

        self._ema_params = [
            t.to(device=p.device, dtype=p.dtype, non_blocking=True).detach().clone() for t, p in zip(loaded_params, params)
        ]
        if self.use_buffers and "ema_buffers" in self._loaded_state:
            bufs = self._buffers(pl_module)
            loaded_bufs = self._loaded_state["ema_buffers"]
            if len(loaded_bufs) == len(bufs):
                self._ema_buffers = [
                    t.to(device=b.device, dtype=b.dtype, non_blocking=True).detach().clone()
                    for t, b in zip(loaded_bufs, bufs)
                ]
            else:
                self._ema_buffers = [b.detach().clone() for b in bufs]
        elif self.use_buffers:
            self._ema_buffers = [b.detach().clone() for b in self._buffers(pl_module)]
        else:
            self._ema_buffers = None

        self._num_updates = int(self._loaded_state.get("num_updates", 0))
        self._last_global_step = int(self._loaded_state.get("last_global_step", -1))
        self._loaded_state = None
        return True

    def _ensure_initialized(self, pl_module: torch.nn.Module) -> None:
        if self._ema_params is not None:
            return
        if not self._restore_loaded_state(pl_module):
            self._init_ema_from_model(pl_module)

    def _update_ema(self, pl_module: torch.nn.Module) -> None:
        self._ensure_initialized(pl_module)
        assert self._ema_params is not None
        params = self._params(pl_module)
        if len(params) != len(self._ema_params):
            self._init_ema_from_model(pl_module)
            params = self._params(pl_module)

        self._num_updates += 1
        decay = min(self.decay, (1.0 + self._num_updates) / (10.0 + self._num_updates))
        with torch.no_grad():
            for ema_p, p in zip(self._ema_params, params):
                ema_p.sub_((1.0 - decay) * (ema_p - p.detach()))
            if self.use_buffers and self._ema_buffers is not None:
                bufs = self._buffers(pl_module)
                if len(bufs) != len(self._ema_buffers):
                    self._ema_buffers = [b.detach().clone() for b in bufs]
                else:
                    for ema_b, b in zip(self._ema_buffers, bufs):
                        ema_b.copy_(b.detach())

    def _backup_and_apply_ema(self, pl_module: torch.nn.Module) -> None:
        if self._ema_applied:
            return
        self._ensure_initialized(pl_module)
        assert self._ema_params is not None

        params = self._params(pl_module)
        self._backup_params = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, ema_p in zip(params, self._ema_params):
                p.copy_(ema_p)

        if self.use_buffers and self._ema_buffers is not None:
            bufs = self._buffers(pl_module)
            self._backup_buffers = [b.detach().clone() for b in bufs]
            with torch.no_grad():
                for b, ema_b in zip(bufs, self._ema_buffers):
                    b.copy_(ema_b)
        else:
            self._backup_buffers = None

        self._ema_applied = True

    def _restore_backup(self, pl_module: torch.nn.Module) -> None:
        if not self._ema_applied:
            return
        params = self._params(pl_module)
        if self._backup_params is not None:
            with torch.no_grad():
                for p, backup in zip(params, self._backup_params):
                    p.copy_(backup)
        if self.use_buffers and self._backup_buffers is not None:
            bufs = self._buffers(pl_module)
            with torch.no_grad():
                for b, backup in zip(bufs, self._backup_buffers):
                    b.copy_(backup)
        self._backup_params = None
        self._backup_buffers = None
        self._ema_applied = False

    def state_dict(self) -> dict[str, Any]:
        if self._ema_params is None:
            return {}
        state = {
            "num_updates": int(self._num_updates),
            "last_global_step": int(self._last_global_step),
            "ema_params": [p.detach().cpu() for p in self._ema_params],
        }
        if self.use_buffers and self._ema_buffers is not None:
            state["ema_buffers"] = [b.detach().cpu() for b in self._ema_buffers]
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._loaded_state = dict(state_dict or {})

    def on_fit_start(self, trainer, pl_module) -> None:
        self._ensure_initialized(pl_module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.sanity_checking:
            return
        global_step = int(getattr(trainer, "global_step", 0))
        if global_step <= self._last_global_step:
            return
        self._last_global_step = global_step
        if global_step < self.update_starting_at_step:
            return
        self._update_ema(pl_module)

    def on_validation_start(self, trainer, pl_module) -> None:
        self._backup_and_apply_ema(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._restore_backup(pl_module)

    def on_test_start(self, trainer, pl_module) -> None:
        self._backup_and_apply_ema(pl_module)

    def on_test_end(self, trainer, pl_module) -> None:
        self._restore_backup(pl_module)

    def on_predict_start(self, trainer, pl_module) -> None:
        self._backup_and_apply_ema(pl_module)

    def on_predict_end(self, trainer, pl_module) -> None:
        self._restore_backup(pl_module)

    def on_exception(self, trainer, pl_module, exception: BaseException) -> None:
        self._restore_backup(pl_module)
