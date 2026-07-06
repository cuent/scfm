import argparse
import os
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import (
    EMAWeightAveraging,
    GradientAccumulationScheduler,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers import WandbLogger

from src.config_overrides import apply_overrides
from src.callbacks import (
    ClusterMetricsCallback,
    EMAWeightWarmUp,
    FIDCallback,
    GradientStatsCallback,
    ODECallback,
    ScatterCallback,
    VAESampleCallback,
)
from src.data import build_datamodule
from src.trainer import FlowMatchingModule


def _configure_reproducibility(train_cfg: dict) -> tuple[bool | str, bool]:
    matmul_precision = str(train_cfg.get("matmul_precision", "medium")).strip().lower()
    if matmul_precision:
        torch.set_float32_matmul_precision(matmul_precision)

    deterministic = bool(train_cfg.get("deterministic", False))
    deterministic_warn_only = bool(train_cfg.get("deterministic_warn_only", True))
    cudnn_benchmark = bool(train_cfg.get("cudnn_benchmark", not deterministic))

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=deterministic_warn_only)
    else:
        torch.use_deterministic_algorithms(False)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = cudnn_benchmark

    trainer_deterministic: bool | str
    if deterministic and deterministic_warn_only:
        trainer_deterministic = "warn"
    else:
        trainer_deterministic = deterministic
    return trainer_deterministic, cudnn_benchmark


def _normalize_devices(value: object) -> int | str:
    if value is None:
        return "auto"
    if isinstance(value, int):
        if value < 1:
            raise ValueError("train.devices must be >= 1.")
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "auto":
            return "auto"
        if lowered.isdigit():
            parsed = int(lowered)
            if parsed < 1:
                raise ValueError("train.devices must be >= 1.")
            return parsed
    raise ValueError("train.devices must be an int or 'auto'.")


def _resolve_auto_accelerator() -> str:
    if torch.cuda.is_available():
        return "gpu"
    return "cpu"


def _resolve_hardware(train_cfg: dict, model: FlowMatchingModule) -> tuple[str, int | str, str]:
    raw_accelerator = train_cfg.get("accelerator", "gpu")
    accelerator = "auto" if raw_accelerator is None else str(raw_accelerator).lower()
    devices = _normalize_devices(train_cfg.get("devices", "auto"))
    raw_strategy = train_cfg.get("strategy", "auto")
    strategy = "auto" if raw_strategy is None else str(raw_strategy)

    if accelerator not in {"auto", "cpu", "gpu"}:
        raise ValueError("train.accelerator must be one of: auto, cpu, gpu.")

    if accelerator == "auto":
        accelerator = _resolve_auto_accelerator()

    if accelerator == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("train.accelerator='gpu' but CUDA is not available.")
        if devices == "auto":
            devices = max(torch.cuda.device_count(), 1)
        if strategy == "auto" and isinstance(devices, int) and devices > 1:
            strategy = "ddp_find_unused_parameters_true" if model.fm_only else "ddp"
        return accelerator, devices, strategy

    if devices == "auto":
        devices = 1
    return accelerator, devices, strategy


def train_model(
    model_cfg: dict,
    train_cfg: dict,
    data_cfg: dict,
    resume_ckpt: str | None = None,
    wandb_id: str | None = None,
    wandb_entity: str | None = None,
):
    trainer_deterministic, cudnn_benchmark = _configure_reproducibility(train_cfg)
    L.seed_everything(train_cfg["seed"], workers=True)

    model_cfg = dict(model_cfg)
    data_cfg = dict(data_cfg)

    resolved_wandb_entity = wandb_entity if wandb_entity is not None else train_cfg.get("wandb_entity")
    if resolved_wandb_entity is not None:
        resolved_wandb_entity = str(resolved_wandb_entity).strip() or None
    wandb_logger = WandbLogger(
        project=f"scfm-{data_cfg['name']}",
        entity=resolved_wandb_entity,
        log_model=False,
        id=wandb_id,
        resume="allow" if wandb_id else None,
    )
    model = FlowMatchingModule(data_cfg["input_shape"], model_cfg, train_cfg)

    accelerator, devices, strategy = _resolve_hardware(train_cfg, model)
    data_cfg.setdefault("pin_memory", accelerator == "gpu")
    datamodule = build_datamodule(data_cfg)

    vae_mode = bool(getattr(model, "use_vae", not model.fm_only))
    fid_cfg = dict(train_cfg["fid"])

    checkpoint_cfg = dict(train_cfg.get("checkpoint", {}))
    checkpoint_filename = str(checkpoint_cfg.get("filename", "epoch-{epoch:04d}"))
    checkpoint_save_last = bool(checkpoint_cfg.get("save_last", True))
    checkpoint_every_n_epochs = max(int(checkpoint_cfg.get("every_n_epochs", 100)), 1)
    checkpoint_cb = ModelCheckpoint(
        monitor=None,
        save_top_k=-1,
        filename=checkpoint_filename,
        save_last=checkpoint_save_last,
        every_n_epochs=checkpoint_every_n_epochs,
        auto_insert_metric_name=False,
        save_on_train_epoch_end=True,
    )
    callbacks = [
        # early_stopping,
        checkpoint_cb,
        ModelSummary(max_depth=2),
    ]

    ema_cfg = train_cfg["ema"]

    grad_acc_cfg = train_cfg["grad_acc"]
    if grad_acc_cfg["enabled"]:
        raw_scheduling = grad_acc_cfg["scheduling"]
        scheduling = {int(epoch): int(factor) for epoch, factor in raw_scheduling.items()}
        callbacks.append(GradientAccumulationScheduler(scheduling=scheduling))

    cluster_cfg = train_cfg["cluster_metrics"]
    if cluster_cfg["enabled"] and vae_mode:
        callbacks.append(
            ClusterMetricsCallback(
                log_train=bool(cluster_cfg["on_train"]),
                log_val=bool(cluster_cfg["on_val"]),
                every_n_epochs=int(cluster_cfg["every_n_epochs"]),
            )
        )

    vae_cfg = dict(train_cfg["vae_samples"])
    if vae_cfg["enabled"] and vae_mode:
        callbacks.append(
            VAESampleCallback(
                every_n_epochs=int(vae_cfg["every_n_epochs"]),
                cfg=vae_cfg,
            )
        )

    scatter_cfg = dict(train_cfg["scatter"])
    if scatter_cfg["enabled"] and vae_mode:
        callbacks.append(
            ScatterCallback(
                every_n_epochs=int(scatter_cfg["every_n_epochs"]),
                cfg=scatter_cfg,
            )
        )

    ode_cfg = dict(train_cfg["ode"])
    if ode_cfg["enabled"]:
        callbacks.append(
            ODECallback(
                every_n_epochs=int(ode_cfg["every_n_epochs"]),
                cfg=ode_cfg,
            )
        )

    if fid_cfg["enabled"]:
        callbacks.append(
            FIDCallback(
                every_n_epochs=int(fid_cfg["every_n_epochs"]),
                cfg=fid_cfg,
            )
        )

    grad_log_cfg = train_cfg["grad_logging"]
    if grad_log_cfg["enabled"]:
        callbacks.append(
            GradientStatsCallback(
                every_n_steps=int(grad_log_cfg["every_n_steps"]),
            )
        )

    # Keep EMA callback last among non-checkpoint callbacks:
    # on_validation_epoch_end then runs custom sampling/FID while EMA weights are still active.
    if ema_cfg["enabled"]:
        if bool(ema_cfg.get("warmup", False)):
            callbacks.append(
                EMAWeightWarmUp(
                    decay=float(ema_cfg["decay"]),
                    update_starting_at_step=int(ema_cfg["start_step"]),
                    use_buffers=bool(ema_cfg["copy_buffers"]),
                )
            )
        else:
            callbacks.append(
                EMAWeightAveraging(
                    decay=float(ema_cfg["decay"]),
                    update_starting_at_step=int(ema_cfg["start_step"]),
                    use_buffers=bool(ema_cfg["copy_buffers"]),
                )
            )

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        precision=train_cfg["precision"],
        profiler=train_cfg["profiler"],
        logger=wandb_logger,
        callbacks=callbacks,
        deterministic=trainer_deterministic,
        benchmark=cudnn_benchmark,
        min_epochs=1,
        max_epochs=train_cfg["max_epochs"],
        gradient_clip_val=train_cfg["max_grad_norm"],
        default_root_dir=train_cfg["save_path"],
    )
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=resume_ckpt)
    if checkpoint_cb.last_model_path:
        ckpt_path = checkpoint_cb.last_model_path
    elif checkpoint_cb.best_model_path:
        ckpt_path = checkpoint_cb.best_model_path
    else:
        ckpt_path = None
    trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/setup_mnist.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a Lightning .ckpt to resume training from (loads optimizer state too).",
    )
    parser.add_argument(
        "--wandb_id",
        type=str,
        default=None,
        help="W&B run id to resume logging into the same run.",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="W&B entity/account to log to. Overrides train.wandb_entity when set.",
    )
    parser.add_argument(
        "--set",
        nargs="+",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values. Supports both '--set a=b b=c' and '--set a=b --set b=c'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with args.config.open("r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    apply_overrides(cfg, args.set)
    train_model(
        model_cfg=cfg["model"],
        train_cfg=cfg["train"],
        data_cfg=cfg["data"],
        resume_ckpt=args.resume,
        wandb_id=args.wandb_id,
        wandb_entity=args.wandb_entity,
    )
