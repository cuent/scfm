from __future__ import annotations

from collections.abc import Iterable

import yaml


def _parse_int_override(raw_value: str) -> int:
    try:
        parsed = int(str(raw_value).strip(), 10)
    except ValueError as exc:
        raise ValueError(f"Cannot cast '{raw_value}' to int") from exc
    return parsed


def _parse_float_override(raw_value: str) -> float:
    try:
        return float(str(raw_value).strip())
    except ValueError as exc:
        raise ValueError(f"Cannot cast '{raw_value}' to float") from exc


def _coerce_override_value(raw_value: str, current_value):
    parsed = yaml.safe_load(raw_value)

    if isinstance(current_value, bool):
        if isinstance(parsed, bool):
            return parsed
        lowered = str(raw_value).strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
        raise ValueError(f"Cannot cast '{raw_value}' to bool")

    if isinstance(current_value, int) and not isinstance(current_value, bool):
        if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
            if isinstance(parsed, float) and not parsed.is_integer():
                raise ValueError(f"Cannot cast '{raw_value}' to int")
            return int(parsed)
        return _parse_int_override(raw_value)

    if isinstance(current_value, float):
        if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
            return float(parsed)
        return _parse_float_override(raw_value)

    if isinstance(current_value, str):
        return str(parsed)

    return parsed


def _resolve_override_path(cfg: dict, raw_key: str) -> list[str]:
    key = str(raw_key).strip()
    if not key:
        raise KeyError("Override key cannot be empty")

    if "." in key:
        return key.split(".")

    if key in cfg:
        return [key]

    matches: list[list[str]] = []
    for section in ("data", "model", "train"):
        section_cfg = cfg.get(section)
        if isinstance(section_cfg, dict) and key in section_cfg:
            matches.append([section, key])

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        choices = ", ".join(".".join(path) for path in matches)
        raise KeyError(f"Ambiguous override key '{key}'. Use dotted path. Matches: {choices}")

    raise KeyError(f"Unknown override key '{key}'. Use dotted path (e.g. train.lambda).")


def _flatten_overrides(overrides: Iterable[object]) -> list[str]:
    expanded: list[str] = []
    for entry in overrides:
        if isinstance(entry, (list, tuple)):
            for sub_entry in entry:
                expanded.extend(str(sub_entry).split())
            continue
        expanded.extend(str(entry).split())
    return expanded


def apply_overrides(cfg: dict, overrides: Iterable[object]) -> None:
    # Supports both argparse styles:
    # - flat list:   ["a=b", "b=c"]
    # - nested list: [["a=b", "b=c"], ["c=d"]]
    expanded: list[str] = []
    expanded.extend(_flatten_overrides(overrides))

    for entry in expanded:
        if "=" not in entry:
            raise ValueError(f"Invalid override '{entry}'. Expected KEY=VALUE (e.g. train.lambda=1.0).")
        raw_key, raw_value = entry.split("=", 1)
        path = _resolve_override_path(cfg, raw_key)

        node = cfg
        for segment in path[:-1]:
            if segment not in node or not isinstance(node[segment], dict):
                raise KeyError(f"Invalid override path at '{segment}' for key '{raw_key}'")
            node = node[segment]

        leaf = path[-1]
        if leaf not in node:
            raise KeyError(f"Unknown override leaf '{leaf}' in key '{raw_key}'")

        old_value = node[leaf]
        new_value = _coerce_override_value(raw_value, old_value)
        node[leaf] = new_value
        print(f"Override applied: {'.'.join(path)} = {new_value} (was {old_value})")
