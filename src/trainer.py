import lightning as L
import torch
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
import torch.nn.functional as F

from src.losses import beta_tcvae_decomposition, beta_vae_regularization
from src.model.cnn.interflow import InterflowVAE as CNNInterflowVAE
from src.timestep_sampling import sample_timesteps

optimizer_map = {"adamW": AdamW, "adam": Adam}


def _split_batch(batch):
    if isinstance(batch, (tuple, list)):
        if len(batch) == 0:
            raise ValueError("Received an empty batch.")
        x = batch[0]
        y = batch[1] if len(batch) > 1 else None
        return x, y

    if isinstance(batch, dict):
        x = batch.get("x", batch.get("image"))
        y = batch.get("y", batch.get("label"))
        if x is None:
            raise ValueError("Expected batch dict to contain 'x' or 'image'.")
        return x, y

    return batch, None


def _normalize_input_shape(input_shape) -> tuple[int, int, int]:
    if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 3:
        raise ValueError(f"input_shape must be a length-3 sequence, got {input_shape!r}")
    return tuple(int(v) for v in input_shape)


class FlowMatchingModule(L.LightningModule):
    def __init__(self, input_shape, model_cfg: dict, train_cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self._compiled = False
        self.data_input_shape = _normalize_input_shape(input_shape)
        if model_cfg.get("vae") is not None:
            raise ValueError("model.vae is not supported in the minimal CNN release.")
        self.model_input_shape = self.data_input_shape
        self.example_input_array = torch.randn(1, *self.model_input_shape)

        self.beta_vae = train_cfg["beta"]
        self.vae_loss_name = str(train_cfg.get("vae_loss", "beta-vae")).strip()
        valid_vae_losses = ("beta-vae", "beta-tcvae")
        if self.vae_loss_name not in valid_vae_losses:
            raise ValueError(f"train.vae_loss must be one of {list(valid_vae_losses)}. Got '{self.vae_loss_name}'.")
        self.lambda_vae = float(train_cfg["lambda"])
        self.kl_free_bits_per_dim = float(train_cfg["kl_free_bits_per_dim"])
        if self.vae_loss_name == "beta-tcvae" and self.kl_free_bits_per_dim > 0.0:
            raise ValueError("train.kl_free_bits_per_dim is currently only supported with train.vae_loss='beta-vae'.")
        self.prior_name = str(model_cfg.get("name", "")).strip().lower()
        self.gmm_kl_name = str(train_cfg.get("gmm_kl", "mc")).strip().lower()
        if self.gmm_kl_name not in {"mc", "vade"}:
            raise ValueError("train.gmm_kl must be one of: mc, vade.")
        self.gmm_kl_mc_samples = max(int(train_cfg.get("gmm_kl_mc_samples", 1)), 1)
        self.gmm_gamma_mc_samples = max(int(train_cfg.get("gmm_gamma_mc_samples", 1)), 1)
        self.gmm_gamma_use_mean = bool(train_cfg.get("gmm_gamma_use_mean", True))
        self.use_vae = self.lambda_vae > 0.0
        self.fm_only = not self.use_vae
        self.skewed_timesteps = bool(train_cfg.get("skewed_timesteps", False))
        self.t_eps = float(train_cfg.get("t_eps", 0.0))
        self.vae_t1_eps = float(train_cfg.get("vae_t1_eps", 0.0))
        if not (0.0 <= self.t_eps < 0.5):
            raise ValueError(f"train.t_eps must be in [0.0, 0.5), got {self.t_eps}")
        if not (0.0 <= self.vae_t1_eps < 1.0):
            raise ValueError(f"train.vae_t1_eps must be in [0.0, 1.0), got {self.vae_t1_eps}")
        backbone = str(model_cfg.get("backbone", "cnn")).lower()
        if backbone != "cnn":
            raise ValueError("This minimal release supports only model.backbone='cnn'.")
        self.model = CNNInterflowVAE(
            self.model_input_shape,
            model_cfg,
            use_vae=self.use_vae,
            skewed_timesteps=self.skewed_timesteps,
            t_eps=self.t_eps,
            vae_t1_eps=self.vae_t1_eps,
        )
        self.optimizer_type = optimizer_map[train_cfg["optimizer"]]
        self.learning_rate = train_cfg["learning_rate"]
        raw_betas = train_cfg.get("optimizer_betas", [0.9, 0.95])
        if not isinstance(raw_betas, (list, tuple)) or len(raw_betas) != 2:
            raise ValueError("train.optimizer_betas must be a list/tuple of two floats, " "e.g. [0.9, 0.95].")
        self.optimizer_betas = (float(raw_betas[0]), float(raw_betas[1]))
        self.decay_lr = bool(train_cfg.get("decay_lr", False))
        self.max_epochs = int(train_cfg["max_epochs"])
        self.lr_scheduler_name = str(train_cfg.get("lr_scheduler", "")).strip().lower()
        self.lr_warmup_epochs = int(train_cfg.get("lr_warmup_epochs", 0))
        self.lr_warmup_start_factor = float(train_cfg.get("lr_warmup_start_factor", 0.01))
        self.lr_min = float(train_cfg.get("lr_min", 1e-6))
        valid_scheduler_names = {"", "constant", "linear", "cosine", "cosine_warmup", "cosine_with_warmup"}
        if self.lr_scheduler_name not in valid_scheduler_names:
            raise ValueError(
                f"train.lr_scheduler must be one of {sorted(valid_scheduler_names)}. Got '{self.lr_scheduler_name}'."
            )
        if self.lr_warmup_epochs < 0:
            raise ValueError(f"train.lr_warmup_epochs must be >= 0, got {self.lr_warmup_epochs}.")
        if not (0.0 < self.lr_warmup_start_factor <= 1.0):
            raise ValueError(
                "train.lr_warmup_start_factor must be in (0.0, 1.0], " f"got {self.lr_warmup_start_factor}."
            )
        if self.lr_min < 0.0:
            raise ValueError(f"train.lr_min must be >= 0.0, got {self.lr_min}.")
        recon_loss_type = str(train_cfg.get("recon_loss", "l2")).lower()
        if recon_loss_type in {"l2", "mse"}:
            self.recon_loss_type = "l2"
        elif recon_loss_type in {"l1", "mae"}:
            self.recon_loss_type = "l1"
        else:
            raise ValueError(f"train.recon_loss must be one of: l2, l1 (aliases: mse, mae). Got '{recon_loss_type}'.")

    def _kl_q_to_prior(self, q_mu: torch.Tensor, q_logvar: torch.Tensor) -> torch.Tensor:
        prior = self.model.prior
        if self.prior_name == "gmm":
            if self.gmm_kl_name == "vade":
                return prior.kl_q_to_prior_vade(
                    q_mu,
                    q_logvar,
                    num_mc_samples_for_gamma=self.gmm_gamma_mc_samples,
                    use_mean_for_gamma=self.gmm_gamma_use_mean,
                )
            return prior.kl_q_to_prior(q_mu, q_logvar, self.gmm_kl_mc_samples)
        return prior.kl_q_to_prior(q_mu, q_logvar, 1)

    def configure_model(self):
        if self.hparams.model_cfg["compile"] and not self._compiled:
            self.model = torch.compile(self.model)
            self._compiled = True

    @property
    def uses_observation_vae(self) -> bool:
        return False

    def _to_tensor(self, x, *, device=None) -> torch.Tensor:
        if torch.is_tensor(x):
            return x.to(device=device) if device is not None else x
        tensor = torch.as_tensor(x)
        return tensor.to(device=device) if device is not None else tensor

    @torch.no_grad()
    def encode_observations(self, x, *, device=None) -> torch.Tensor:
        return self._to_tensor(x, device=device)

    def _decode_observations_impl(self, x, *, device=None) -> torch.Tensor:
        return self._to_tensor(x, device=device)

    @torch.no_grad()
    def decode_observations(self, x, *, device=None) -> torch.Tensor:
        return self._decode_observations_impl(x, device=device)

    @torch.inference_mode()
    def transform(self, X, device=None):
        X_model = self.encode_observations(X, device=device)
        return self.model.transform(X_model, device=device)

    @torch.inference_mode()
    def reconstruct(self, X, device=None):
        X_model = self.encode_observations(X, device=device)
        recon = self.model.reconstruct(X_model, device=device)
        recon = self.decode_observations(recon, device=device)
        return recon.detach().cpu()

    @torch.inference_mode()
    def generate(self, z_mu=None, n=1, device=None):
        generated = self.model.generate(z_mu=z_mu, n=n, device=device)
        generated = self.decode_observations(generated, device=device)
        return generated.detach().cpu()

    def _resolve_dataset_size(self, data_split: str, batch_size: int) -> int:
        trainer = getattr(self, "trainer", None)
        datamodule = getattr(trainer, "datamodule", None)
        split_name = data_split.rstrip("/").split("/", 1)[0]
        if datamodule is not None:
            try:
                split_size = int(getattr(datamodule, f"{split_name}_size"))
            except Exception:
                split_size = 0
            if split_size > 0:
                return max(split_size, batch_size)
        return batch_size

    @torch.inference_mode()
    def build_eval_x0(self, x1: torch.Tensor, include_fast: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        x1 = self.encode_observations(x1, device=self.device)
        x0 = torch.randn_like(x1)

        if self.fm_only:
            return x0, None

        if hasattr(self.model, "sample_latent"):
            z = self.model.sample_latent(x1)
        else:
            z = self.model.encoder.sample(x1)
        x0_flat = x0.view(x1.shape[0], -1)
        x0_flat[:, : self.hparams.model_cfg["latent_dim"]] = z
        x0 = x0_flat.view(*x1.shape)

        if not include_fast:
            return x0, None

        fast_cfg = self.hparams.train_cfg["sampler"]["fast"]
        x1_fake, _, _ = self.model.decoder(z)
        t = float(fast_cfg["t0"])
        xt = t * x1_fake + (1 - t) * x0
        return x0, xt

    def do_base_terms(self) -> bool:
        return True
        base_every = 20
        warmup = 2000
        if self.global_step < warmup:
            return False
        return (self.global_step % base_every) == 0

    def _forward_fm_only(self, x):
        B = x.shape[0]
        x0 = torch.randn_like(x)
        t = sample_timesteps(
            num_samples=B,
            device=x.device,
            skewed_timesteps=self.skewed_timesteps,
            t_eps=self.t_eps,
        )
        t_ = t.view(-1, *([1] * (x.ndim - 1)))
        xt = (1.0 - t_) * x0 + t_ * x
        v_pred, _ = self.model.encoder.vt(xt.detach(), t.detach())
        v_target = x - x0
        fm_loss = F.mse_loss(v_pred, v_target.detach(), reduction="mean")
        zero = torch.zeros((), device=x.device, dtype=fm_loss.dtype)
        return fm_loss, fm_loss, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero

    def forward(self, x, curr_lambda=None, dataset_size: int | None = None):
        if curr_lambda is None:
            curr_lambda = self.lambda_vae
        curr_lambda = float(curr_lambda)

        if curr_lambda <= 0.0:
            return self._forward_fm_only(x)

        if self.fm_only:
            raise RuntimeError("curr_lambda > 0 requires decoder/prior, but fm_only model was built")

        v_pred, v_target, mu_dec, mu_z, logvar, mu_eps, z = self.model(x)
        z_dim = mu_z.shape[-1]
        kl_raw_per_sample = self._kl_q_to_prior(mu_z, logvar)
        if dataset_size is None:
            dataset_size = x.shape[0]
        dataset_size = max(int(dataset_size), x.shape[0])
        if self.vae_loss_name == "beta-vae":
            kl_loss, kl_floor_active_frac, latent_regularizer_loss = beta_vae_regularization(
                kl_raw_per_sample,
                z_dim,
                beta=self.beta_vae,
                kl_free_bits_per_dim=self.kl_free_bits_per_dim,
            )
            mi_loss = torch.zeros((), device=kl_loss.device, dtype=kl_loss.dtype)
            tc_loss = torch.zeros((), device=kl_loss.device, dtype=kl_loss.dtype)
            dw_kl_loss = torch.zeros((), device=kl_loss.device, dtype=kl_loss.dtype)
        else:
            mi_per_sample, tc_per_sample, dw_kl_per_sample = beta_tcvae_decomposition(
                z,
                mu_z,
                logvar,
                self.model.prior,
                dataset_size=dataset_size,
            )
            mi_loss = (mi_per_sample / z_dim).mean()
            tc_loss = (tc_per_sample / z_dim).mean()
            dw_kl_loss = (dw_kl_per_sample / z_dim).mean()
            kl_loss = mi_loss + tc_loss + dw_kl_loss
            kl_floor_active_frac = torch.zeros((), device=kl_loss.device, dtype=kl_loss.dtype)
            latent_regularizer_loss = mi_loss + self.beta_vae * tc_loss + dw_kl_loss

        if self.recon_loss_type == "l1":
            pixel_recon_loss = F.l1_loss(mu_dec, x, reduction="mean")
        else:
            pixel_recon_loss = F.mse_loss(mu_dec, x, reduction="mean")
        recon_loss = pixel_recon_loss
        fm_loss = F.mse_loss(v_pred, v_target, reduction="mean")
        l2_eps = 0.5 * (mu_eps**2).mean()
        kl_raw_loss = (kl_raw_per_sample / z_dim).mean()
        loss_vae = recon_loss + latent_regularizer_loss

        loss = fm_loss + curr_lambda * (loss_vae + l2_eps)
        return (
            loss,
            fm_loss,
            loss_vae,
            recon_loss,
            pixel_recon_loss,
            kl_loss,
            l2_eps,
            kl_raw_loss,
            kl_floor_active_frac,
            mi_loss,
            tc_loss,
            dw_kl_loss,
            latent_regularizer_loss,
        )

    def model_step(self, batch, data_split):
        x, y = _split_batch(batch)
        x = self.encode_observations(x, device=self.device)
        curr_lambda = self.lambda_vae
        dataset_size = self._resolve_dataset_size(data_split, batch_size=x.shape[0])
        (
            loss,
            loss_fm,
            loss_vae,
            recon_loss,
            pixel_recon_loss,
            kl_loss,
            l2_eps,
            kl_raw_loss,
            kl_floor_active_frac,
            mi_loss,
            tc_loss,
            dw_kl_loss,
            latent_regularizer_loss,
        ) = self(x, curr_lambda=curr_lambda, dataset_size=dataset_size)
        trainer = getattr(self, "trainer", None)
        sync_dist = getattr(trainer, "world_size", 1) > 1

        if data_split == "train/":
            loss = loss if self.do_base_terms() else loss_fm
        else:
            loss = loss

        self.log(f"{data_split}lambda_vae_current", curr_lambda, on_step=False, on_epoch=True, sync_dist=sync_dist)
        self.log(f"{data_split}loss_fm", loss_fm, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist)
        self.log(f"{data_split}loss_vae", loss_vae, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist)
        self.log(
            f"{data_split}recon_loss", recon_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist
        )
        self.log(
            f"{data_split}recon_pixel_loss",
            pixel_recon_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )
        self.log(
            f"{data_split}kl_raw_loss",
            kl_raw_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )
        self.log(f"{data_split}kl_loss", kl_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=sync_dist)
        self.log(
            f"{data_split}kl_free_bits_active_frac",
            kl_floor_active_frac,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )
        self.log(
            f"{data_split}kl_mi_loss",
            mi_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )
        self.log(
            f"{data_split}kl_tc_loss",
            tc_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )
        self.log(
            f"{data_split}kl_dw_kl_loss",
            dw_kl_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=sync_dist,
        )

        self.log(f"{data_split}loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=sync_dist)
        self.log(f"{data_split}kl_weighted", latent_regularizer_loss, on_step=False, on_epoch=True, sync_dist=sync_dist)
        self.log(
            f"{data_split}loss_vae_weighted", curr_lambda * loss_vae, on_step=False, on_epoch=True, sync_dist=sync_dist
        )
        self.log(
            f"{data_split}kl_free_bits_per_dim",
            self.kl_free_bits_per_dim,
            on_step=False,
            on_epoch=True,
            sync_dist=sync_dist,
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self.model_step(batch, "train/")

    def validation_step(self, batch, batch_idx):
        self.model_step(batch, "val/")

    def test_step(self, batch, batch_idx):
        self.model_step(batch, "test/")

    def configure_optimizers(self):
        optimizer = self.optimizer_type(params=self.parameters(), lr=self.learning_rate, betas=self.optimizer_betas)
        scheduler_name = self.lr_scheduler_name
        if scheduler_name == "":
            scheduler_name = "linear" if self.decay_lr else "constant"

        if scheduler_name == "linear":
            scheduler = LinearLR(
                optimizer,
                total_iters=self.max_epochs,
                start_factor=1.0,
                end_factor=1e-8 / float(self.learning_rate),
            )
        elif scheduler_name == "constant":
            scheduler = ConstantLR(
                optimizer,
                total_iters=self.max_epochs,
                factor=1.0,
            )
        else:
            if self.lr_warmup_epochs >= self.max_epochs:
                raise ValueError(
                    "train.lr_warmup_epochs must be < train.max_epochs when using cosine scheduler. "
                    f"Got warmup={self.lr_warmup_epochs}, max_epochs={self.max_epochs}."
                )
            if self.lr_warmup_epochs > 0:
                warmup = LinearLR(
                    optimizer,
                    total_iters=self.lr_warmup_epochs,
                    start_factor=self.lr_warmup_start_factor,
                    end_factor=1.0,
                )
                cosine = CosineAnnealingLR(
                    optimizer,
                    T_max=self.max_epochs - self.lr_warmup_epochs,
                    eta_min=self.lr_min,
                )
                scheduler = SequentialLR(
                    optimizer,
                    schedulers=[warmup, cosine],
                    milestones=[self.lr_warmup_epochs],
                )
            else:
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=self.max_epochs,
                    eta_min=self.lr_min,
                )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }
