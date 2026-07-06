import matplotlib.pyplot as plt
import wandb
import numpy as np
import torch
from torchvision.utils import make_grid


def log_image_grid(
    images,
    name="samples/grid",
    nrows=10,
    ncols=10,
    step=None,
    normalize=True,
    value_range=(-1, 1),
):
    """
    pl_module: your LightningModule (so we can use pl_module.logger / pl_module.loggers)
    images: Tensor (N,C,H,W) or (N,H,W) or (N,784)
    Logs a single grid image.
    """
    if images is None:
        return

    X = images
    if not torch.is_tensor(X):
        X = torch.tensor(X)

    X = X.detach()

    # (N,784) -> (N,1,28,28)
    if X.ndim == 2 and X.shape[1] == 784:
        X = X.view(-1, 1, 28, 28)

    # (N,H,W) -> (N,1,H,W)
    if X.ndim == 3:
        X = X.unsqueeze(1)

    # If you accidentally pass a single image (C,H,W) -> (1,C,H,W)
    if X.ndim == 3:
        X = X.unsqueeze(0)

    assert X.ndim == 4, f"Expected (N,C,H,W); got {tuple(X.shape)}"

    # Make grid (C, H_grid, W_grid)
    grid = make_grid(
        X,
        nrow=nrows,
        normalize=normalize,
        value_range=value_range,
    )

    # Log to W&B
    grid_hwc = grid.permute(1, 2, 0).cpu().numpy()

    if wandb.run is not None:
        wandb.log(
            {name: wandb.Image(grid_hwc)},
            step=step,
            commit=False,
        )


def log_latent_scatter(z, means, x, y, name="plots/latent_scatter", step=None, device=None):
    """
    Scatter plot of encoder means z = qϕ(z|x) vs labels.
    """
    if z.shape[1] != 2:
        from sklearn.manifold import TSNE

        tse = TSNE(n_components=2, init="random", random_state=0)
        d = tse.fit_transform(np.concatenate([z, means], axis=0))
        z = d[: z.shape[0]]
        means = d[z.shape[0] :]

    fig = plt.figure(figsize=(8, 6))
    sc = plt.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=10)
    cbar = plt.colorbar(sc, ticks=range(10))
    cbar.set_label("digit")
    plt.scatter(means[:, 0], means[:, 1], c="black", marker="X", s=200, edgecolors="white", linewidths=1.5)
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.title("Latent space (encoder means)")
    plt.grid(True, linestyle=":", linewidth=0.5)

    if wandb.run is not None:
        wandb.log({name: wandb.Image(fig)}, step=step, commit=False)
    plt.close(fig)


def log_latent_manifold(model, anchor_X, grid_n=15, name="samples/latent_manifold", step=None):
    """
    Build a grid over the 2D latent bbox from anchor_X, decode, and log as image grid.
    anchor_X: (N,784) or (N,28,28) in [0,1]
    """
    if torch.is_tensor(anchor_X):
        X_np = anchor_X.detach().cpu().numpy().astype(np.float32)
    else:
        X_np = np.asarray(anchor_X, dtype=np.float32)
    if X_np.ndim == 3:
        X_np = X_np.reshape(X_np.shape[0], -1)
    if X_np.max() > 1.0:
        X_np = X_np / 255.0

    z_mu = model.transform(X_np)  # (N,2)
    z_min = z_mu.min(axis=0)
    z_max = z_mu.max(axis=0)

    z0_vals = np.linspace(z_min[0], z_max[0], grid_n)
    z1_vals = np.linspace(z_min[1], z_max[1], grid_n)
    Z = np.stack(np.meshgrid(z0_vals, z1_vals), axis=-1).reshape(-1, 2).astype(np.float32)

    x_gen = model.generate(Z)  # (grid_n^2, 784) in [0,1]
    log_image_grid(x_gen, name=name, nrows=grid_n, ncols=grid_n, step=step)
