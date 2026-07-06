from __future__ import annotations

from typing import Any


def _require_dict(node: Any, key_path: str) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise ValueError(f"Expected '{key_path}' to be a mapping, got {type(node).__name__}.")
    return node


def get_cnn_encoder_config(model_cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Resolve the compact CNN encoder config from:
    - model.cnn.encoder
    - model.cnn.encoder_heads
    """
    cnn_cfg = model_cfg.get("cnn")
    if isinstance(cnn_cfg, dict):
        enc = cnn_cfg.get("encoder")
        heads = cnn_cfg.get("encoder_heads")
        if enc is not None and heads is not None:
            return _require_dict(enc, "model.cnn.encoder"), _require_dict(heads, "model.cnn.encoder_heads")

    raise KeyError("Missing CNN encoder configuration. Expected 'model.cnn.{encoder,encoder_heads}'.")


def get_cnn_decoder_config(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve compact CNN decoder config from:
    - model.cnn.decoder
    """
    cnn_cfg = model_cfg.get("cnn")
    if isinstance(cnn_cfg, dict):
        dec = cnn_cfg.get("decoder")
        if dec is not None:
            return _require_dict(dec, "model.cnn.decoder")

    raise KeyError("Missing CNN decoder configuration. Expected 'model.cnn.decoder'.")
