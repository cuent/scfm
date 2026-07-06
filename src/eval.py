from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.log_utils import log_image_grid, log_latent_scatter


def _split_dataset_item(item):
    if isinstance(item, (tuple, list)):
        x = item[0]
        y = item[1] if len(item) > 1 else None
        return x, y

    if isinstance(item, dict):
        x = item.get("x", item.get("image"))
        y = item.get("y", item.get("label"))
        return x, y

    return item, None


def _sample_dataset(dataset, n: int, return_labels: bool = False):
    n = int(n)
    if n <= 0:
        raise ValueError("n must be >= 1")
    if dataset is None:
        raise ValueError("dataset is required for sample logging")
    if len(dataset) == 0:
        raise ValueError("dataset is empty")

    replace = len(dataset) < n
    idx = np.random.choice(len(dataset), size=n, replace=replace)

    xs = []
    ys = []
    has_all_labels = True

    for i in idx:
        x_i, y_i = _split_dataset_item(dataset[int(i)])
        xs.append(x_i)
        if return_labels:
            if y_i is None:
                has_all_labels = False
            ys.append(y_i)

    X = torch.stack(xs, dim=0)
    if not return_labels:
        return X

    if not has_all_labels:
        return X, None

    y = np.asarray(ys)
    return X, y


def evaluate_Lk_fullset(model, data_loader, k=100, device=None):
    """Compute L_k over the full dataset and return aggregate stats."""
    if device is None:
        device = model.device

    vals = []
    std = []
    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, (tuple, list)):
                xb = batch[0]
            elif isinstance(batch, dict):
                xb = batch.get("x", batch.get("image"))
            else:
                xb = batch
            xb = xb.to(device)

            batch_Lk, batch_Lk_std = model.evaluate_Lk(xb, k=k, batch_reduce="none")
            vals.append(batch_Lk)
            std.append(batch_Lk_std)

    vals = torch.cat(vals, dim=0)
    std = torch.cat(std, dim=0)
    return vals.mean().item(), std.min().item(), std.max().item(), std.mean().item()


def _is_mnist_like_batch(X: torch.Tensor) -> bool:
    return (X.ndim == 2) or (X.ndim == 4 and X.shape[1] == 1 and X.shape[2] == 28 and X.shape[3] == 28)


def _log_ode_outputs(traj: torch.Tensor, step: int, traj_steps: int, traj_samples: int, prefix: str):
    log_image_grid(traj[-1], name=f"samples/{prefix}", nrows=10, ncols=10, step=step)

    T = traj.shape[0]
    if T > traj_steps:
        t_idx = (torch.arange(traj_steps, device=traj.device) * (T - 1) // max(traj_steps - 1, 1)).long()
        traj = traj[t_idx]

    traj_subset = traj[:, :traj_samples]
    T_vis, N_vis, C, H, W = traj_subset.shape
    traj_vis = traj_subset.reshape(T_vis * N_vis, C, H, W)
    log_image_grid(traj_vis, name=f"samples/traj-{prefix}", nrows=traj_samples, ncols=traj_steps, step=step)


def run_vae_sample_logging(model, dataset, step: int, cfg: dict[str, Any], device=None):
    sample_n = int(cfg["sample_n"])
    X = _sample_dataset(dataset, n=sample_n, return_labels=False)
    has_vae = bool(getattr(model, "use_vae", True))

    if bool(cfg["log_raw"]):
        log_image_grid(X, name="samples/test_raw", nrows=10, ncols=10, step=step)

    if bool(cfg["log_recon"]) and has_vae:
        recons = model.reconstruct(X, device=device)
        log_image_grid(recons, name="samples/recon", nrows=10, ncols=10, step=step)

    if bool(cfg["log_prior"]) and has_vae:
        prior = model.generate(n=sample_n, device=device)
        log_image_grid(prior, name="samples/prior", nrows=10, ncols=10, step=step)


def run_scatter_logging(model, dataset, step: int, cfg: dict[str, Any], device=None):
    inner_model = getattr(model, "model", model)
    if not hasattr(inner_model, "prior"):
        return
    sample_n = int(cfg["sample_n"])
    Xs, ys = _sample_dataset(dataset, n=sample_n, return_labels=True)
    if ys is None or not _is_mnist_like_batch(Xs):
        return

    z = []
    for i in range(0, Xs.shape[0], 100):
        z.append(model.transform(Xs[i : i + 100], device=device))
    Zs = np.concatenate(z, axis=0)  # (n,d)
    means = inner_model.prior.means.detach().cpu().numpy()
    log_latent_scatter(Zs, means, Xs, ys, name="plots/latent_scatter", step=step)


def run_ode_logging(
    dataset,
    step: int,
    cfg: dict[str, Any],
    solver_ode_full,
    solver_ode_fast=None,
    decode_observations=None,
):
    sample_n = int(cfg["sample_n"])
    X = _sample_dataset(dataset, n=sample_n, return_labels=False)
    full = solver_ode_full(X, return_intermediates=True)

    if isinstance(full, list):
        full = torch.stack(full, dim=0)
    if decode_observations is not None:
        full = decode_observations(full)
    _log_ode_outputs(
        traj=full,
        step=step,
        traj_steps=int(cfg["traj_steps"]),
        traj_samples=int(cfg["traj_samples"]),
        prefix="sampler_ode_full",
    )

    if solver_ode_fast is not None:
        fast = solver_ode_fast(X, return_intermediates=True)
        if fast is None:
            return
        if isinstance(fast, list):
            fast = torch.stack(fast, dim=0)
        if decode_observations is not None:
            fast = decode_observations(fast)
        _log_ode_outputs(
            traj=fast,
            step=step,
            traj_steps=int(cfg["traj_steps"]),
            traj_samples=int(cfg["traj_samples"]),
            prefix="sampler_ode_fast",
        )
