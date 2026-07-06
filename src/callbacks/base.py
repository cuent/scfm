from __future__ import annotations

from typing import Any

from lightning.pytorch.callbacks import Callback


class BaseLoggingCallback(Callback):
    def __init__(
        self,
        every_n_epochs: int = 1,
        cfg: dict | None = None,
    ):
        self.every_n_epochs = max(int(every_n_epochs), 1)
        self.cfg = dict(cfg or {})

    @staticmethod
    def _resolve_dataset(datamodule) -> Any | None:
        if datamodule is None:
            return None
        val_loader = datamodule.val_dataloader()
        return getattr(val_loader, "dataset", None)

    def _should_run(self, trainer) -> bool:
        if trainer.sanity_checking:
            return False
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return False
        if not trainer.is_global_zero:
            return False
        return True


_BaseLoggingCallback = BaseLoggingCallback
