from __future__ import annotations

from typing import Any

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from munkres import Munkres
from sklearn.metrics.cluster import normalized_mutual_info_score


def cluster_acc(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Clustering accuracy with optimal label matching (Hungarian algorithm).

    Args:
        y_pred: (N,) predicted cluster ids
        y_true: (N,) ground truth labels

    Returns:
        accuracy in [0,1]
    """
    y_pred = y_pred.astype(np.int64)
    y_true = y_true.astype(np.int64)

    assert y_pred.shape == y_true.shape

    dim = max(y_pred.max(), y_true.max()) + 1

    w = np.zeros((dim, dim), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_true[i], y_pred[i]] += 1

    cost = w.max() - w
    indices = Munkres().compute(cost)
    total = sum(w[i, j] for i, j in indices)

    return total / y_pred.size


class ClusterMetricsCallback(Callback):
    def __init__(self, log_train: bool = True, log_val: bool = True, every_n_epochs: int = 1):
        self.log_train = bool(log_train)
        self.log_val = bool(log_val)
        self.every_n_epochs = max(int(every_n_epochs), 1)
        self._train_true: list[torch.Tensor] = []
        self._train_pred: list[torch.Tensor] = []
        self._val_true: list[torch.Tensor] = []
        self._val_pred: list[torch.Tensor] = []
        self._run_train_epoch = False
        self._run_val_epoch = False

    def _should_run(self, trainer) -> bool:
        if trainer.sanity_checking:
            return False
        return (trainer.current_epoch + 1) % self.every_n_epochs == 0

    @staticmethod
    @torch.no_grad()
    def _predict_cluster(pl_module, x: torch.Tensor) -> torch.Tensor:
        x = pl_module.encode_observations(x, device=pl_module.device)
        if hasattr(pl_module.model, "encode"):
            mu, logvar = pl_module.model.encode(x)
        else:
            mu, logvar = pl_module.model.encoder(x)

        if hasattr(pl_module.model.prior, "predict_cluster_vade"):
            k_hat = pl_module.model.prior.predict_cluster_vade(mu, logvar, use_mean=True)
        else:
            _, _, k_hat = pl_module.model.prior.component_posterior(mu)
        return k_hat.detach().cpu().view(-1)

    @staticmethod
    def _to_label_tensor(y: Any) -> torch.Tensor | None:
        if y is None:
            return None

        if isinstance(y, torch.Tensor):
            y = y.detach().cpu()
            if y.ndim > 1:
                if y.dtype.is_floating_point:
                    y = y.argmax(dim=-1)
                y = y.view(-1)
            return y.long().view(-1)

        return None

    def _append(self, pl_module, batch, y_true_store: list[torch.Tensor], y_pred_store: list[torch.Tensor]):
        if not hasattr(pl_module, "model") or not hasattr(pl_module.model, "prior"):
            return

        if isinstance(batch, (tuple, list)):
            if len(batch) < 2:
                return
            x, y = batch[0], batch[1]
        elif isinstance(batch, dict):
            x = batch.get("x", batch.get("image"))
            y = batch.get("y", batch.get("label"))
            if x is None:
                return
        else:
            return

        y_true = self._to_label_tensor(y)
        if y_true is None:
            return
        y_pred = self._predict_cluster(pl_module, x)
        if y_pred.numel() != y_true.numel():
            return
        y_true_store.append(y_true)
        y_pred_store.append(y_pred)

    @staticmethod
    def _log_split(pl_module, split: str, y_true_store: list[torch.Tensor], y_pred_store: list[torch.Tensor]):
        if len(y_true_store) == 0:
            return
        y_true = torch.cat(y_true_store).numpy()
        y_pred = torch.cat(y_pred_store).numpy()
        nmi = normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")
        acc = cluster_acc(y_pred, y_true)
        pl_module.log(f"{split}/nmi_full", float(nmi), on_step=False, on_epoch=True, prog_bar=True, rank_zero_only=True)
        pl_module.log(f"{split}/acc_full", float(acc), on_step=False, on_epoch=True, prog_bar=True, rank_zero_only=True)

    def on_train_epoch_start(self, trainer, pl_module):
        self._run_train_epoch = self.log_train and self._should_run(trainer)
        self._train_true.clear()
        self._train_pred.clear()

    def on_validation_epoch_start(self, trainer, pl_module):
        self._run_val_epoch = self.log_val and self._should_run(trainer)
        self._val_true.clear()
        self._val_pred.clear()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self._run_train_epoch:
            return
        self._append(pl_module, batch, self._train_true, self._train_pred)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self._run_val_epoch:
            return
        self._append(pl_module, batch, self._val_true, self._val_pred)

    def on_train_epoch_end(self, trainer, pl_module):
        if self._run_train_epoch and trainer.is_global_zero:
            self._log_split(pl_module, "train", self._train_true, self._train_pred)

    def on_validation_epoch_end(self, trainer, pl_module):
        if self._run_val_epoch and trainer.is_global_zero:
            self._log_split(pl_module, "val", self._val_true, self._val_pred)
