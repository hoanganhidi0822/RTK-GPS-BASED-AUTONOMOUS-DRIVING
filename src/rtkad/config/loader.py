"""YAML -> typed configuration.

Layout of a configuration directory::

    configs/
      vehicle.yaml        top-level keys: vehicle, actuator
      localization.yaml   gnss, localization
      map.yaml            map, routing, route
      planner.yaml        planning
      controller.yaml     control
      perception.yaml     perception
      system.yaml         system
      runtime.yaml        runtime
      visualization.yaml  visualization
      hmi.yaml            hmi
      simulation.yaml     simulation
      profiles/<name>.yaml  overlay applied last (deep merge), selects the profile

Every module file is optional (schema defaults apply). Keys are validated strictly: an
unknown key, a wrong type or an out-of-range value raises :class:`ConfigError` naming the
offending path, e.g. ``planning.frenet.dt_s: must be > 0``.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

import yaml

from rtkad.common.errors import ConfigError
from rtkad.config.schema import StackConfig

T = TypeVar("T")

MODULE_FILES = (
    "vehicle.yaml",
    "localization.yaml",
    "map.yaml",
    "planner.yaml",
    "controller.yaml",
    "perception.yaml",
    "system.yaml",
    "runtime.yaml",
    "visualization.yaml",
    "hmi.yaml",
    "simulation.yaml",
)


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base`` (overlay wins; lists are replaced)."""
    out: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def load_raw_config(
    config_dir: str | Path,
    profile: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge module files, the profile overlay and explicit overrides into one dict."""
    root = Path(config_dir)
    if not root.is_dir():
        raise ConfigError(f"configuration directory not found: {root}")
    merged: dict[str, Any] = {}
    owners: dict[str, str] = {}
    for name in MODULE_FILES:
        path = root / name
        if not path.exists():
            continue
        data = _read_yaml(path)
        for key in data:
            if key in owners:
                raise ConfigError(f"section '{key}' defined in both {owners[key]} and {name}")
            owners[key] = name
        merged.update(data)
    if profile is not None:
        profile_path = root / "profiles" / f"{profile}.yaml"
        if not profile_path.exists():
            available = sorted(p.stem for p in (root / "profiles").glob("*.yaml"))
            raise ConfigError(f"unknown profile '{profile}' (available: {available})")
        merged = deep_merge(merged, _read_yaml(profile_path))
        merged = deep_merge(merged, {"profile": {"name": profile}})
    if overrides:
        merged = deep_merge(merged, overrides)
    return merged


def load_config(
    config_dir: str | Path,
    profile: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> StackConfig:
    """Load and validate the complete stack configuration.

    ``base_dir`` (default: parent of ``config_dir``) anchors relative file paths.
    """
    raw = load_raw_config(config_dir, profile, overrides)
    base = Path(base_dir) if base_dir is not None else Path(config_dir).resolve().parent
    raw = dict(raw)
    raw["base_dir"] = base
    return from_dict(StackConfig, raw)


def parse_override(expression: str) -> dict[str, Any]:
    """``"planning.frenet.dt_s=0.2"`` -> ``{"planning": {"frenet": {"dt_s": 0.2}}}``."""
    if "=" not in expression:
        raise ConfigError(f"override must look like key.path=value (got {expression!r})")
    key, raw_value = expression.split("=", 1)
    value = yaml.safe_load(raw_value)
    out: dict[str, Any] = {}
    cursor = out
    parts = key.strip().split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return out


# --------------------------------------------------------------------------- conversion


def from_dict(cls: type[T], data: Any, path: str = "") -> T:
    """Build dataclass ``cls`` from ``data`` with strict key and type checking."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path or cls.__name__}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{path or cls.__name__}: unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for name, fld in fields.items():
        sub = f"{path}.{name}" if path else name
        if name in data:
            kwargs[name] = _convert(hints[name], data[name], sub)
        elif fld.default is dataclasses.MISSING and fld.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{sub}: required key missing")
    try:
        return cls(**kwargs)
    except ConfigError:
        raise
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"{path or cls.__name__}: {exc}") from exc


def _convert(tp: Any, value: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if tp is Any:
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None:
            if type(None) in args:
                return None
            raise ConfigError(f"{path}: value must not be null")
        errors = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _convert(arg, value, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError("; ".join(errors))
    if value is None:
        raise ConfigError(f"{path}: value must not be null")
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return from_dict(tp, value, path)
    if isinstance(tp, type) and issubclass(tp, Enum):
        return _convert_enum(tp, value, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected int, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected string, got {value!r}")
        return value
    if tp is Path:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{path}: expected a path, got {value!r}")
        return Path(value)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise ConfigError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _convert(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        return [_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping, got {value!r}")
        key_t, val_t = args
        return {
            _convert(key_t, k, f"{path}.<key>"): _convert(val_t, v, f"{path}.{k}")
            for k, v in value.items()
        }
    raise ConfigError(f"{path}: unsupported config type {tp!r}")


def _convert_enum(enum_t: type[Enum], value: Any, path: str) -> Enum:
    if isinstance(value, enum_t):
        return value
    if isinstance(value, str):
        for member in enum_t:
            if value.upper() == member.name or value == member.value:
                return member
    else:
        for member in enum_t:
            if value == member.value:
                return member
    choices = [m.name.lower() for m in enum_t]
    raise ConfigError(f"{path}: invalid value {value!r} (choices: {choices})")


def to_dict(obj: Any) -> Any:
    """Convert a config dataclass back into plain YAML-serialisable data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.name.lower()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {to_dict(k): to_dict(v) for k, v in obj.items()}
    return obj
