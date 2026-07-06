from __future__ import annotations

import inspect
from typing import Any

from .mnist import MNISTDataModule


DATAMODULE_REGISTRY: dict[str, tuple[type, dict[str, Any]]] = {
    "mnist": (MNISTDataModule, {}),
}


def get_supported_datasets() -> list[str]:
    return sorted(DATAMODULE_REGISTRY)


def build_datamodule(data_cfg: dict[str, Any]):
    dataset_name = data_cfg["name"].lower()
    if dataset_name not in DATAMODULE_REGISTRY:
        supported = ", ".join(get_supported_datasets())
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected one of: {supported}")

    data_cls, extra_kwargs = DATAMODULE_REGISTRY[dataset_name]
    sig = inspect.signature(data_cls.__init__)
    init_kwargs = {key: value for key, value in data_cfg.items() if key != "name" and key in sig.parameters}

    if "num_workers" in init_kwargs:
        init_kwargs["num_workers"] = int(init_kwargs["num_workers"])
    if "prefetch_factor" in init_kwargs:
        init_kwargs["prefetch_factor"] = int(init_kwargs["prefetch_factor"])
    for bool_key in ("full_train", "pin_memory"):
        if bool_key in init_kwargs:
            init_kwargs[bool_key] = bool(init_kwargs[bool_key])

    init_kwargs.update(extra_kwargs)
    return data_cls(**init_kwargs)
