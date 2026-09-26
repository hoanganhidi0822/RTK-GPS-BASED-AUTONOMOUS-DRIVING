from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from rtkad.common.errors import ConfigError
from rtkad.config.loader import MODULE_FILES, from_dict, load_config, parse_override, to_dict
from rtkad.config.schema import (
    FrenetConfig,
    InitialSpeedMode,
    ProfileMode,
    SpeedBandConfig,
    StackConfig,
)
from rtkad.msgs.localization import FixQuality
from rtkad.msgs.perception import ObjectClass

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"


@pytest.mark.parametrize("profile", [None, "sim", "vehicle", "replay"])
def test_shipped_configs_load(profile: str | None) -> None:
    cfg = load_config(CONFIGS, profile)
    assert cfg.base_dir == REPO
    assert cfg.localization.rtk_qualities == (FixQuality.RTK_FIXED, FixQuality.INS_FUSION)
    assert cfg.perception.detector.class_map[1] is ObjectClass.CYCLIST
    if profile is not None:
        assert cfg.profile.name == profile
        assert cfg.profile.mode is ProfileMode(profile)


def test_yaml_matches_schema_defaults() -> None:
    """The YAML files document the schema defaults (no hidden divergence)."""
    cfg = load_config(CONFIGS)
    defaults = StackConfig(base_dir=cfg.base_dir)
    assert _rounded(to_dict(cfg)) == _rounded(to_dict(defaults))


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _yaml_keys(data: dict[str, Any], prefix: str = "") -> set[str]:
    keys = set()
    for k, v in data.items():
        keys.add(f"{prefix}{k}")
        if isinstance(v, dict) and k not in ("class_map", "sounds"):
            keys |= _yaml_keys(v, f"{prefix}{k}.")
    return keys


def test_yaml_files_document_every_parameter() -> None:
    import typing

    raw: dict[str, Any] = {}
    for name in MODULE_FILES:
        raw.update(yaml.safe_load((CONFIGS / name).read_text()))
    documented = _yaml_keys(raw)
    hints = typing.get_type_hints(StackConfig)
    missing = []
    for section in raw:
        cls = hints[section]
        missing += [k for k in _schema_keys_typed(cls, f"{section}.") if k not in documented]
    assert missing == []


def _schema_keys_typed(cls: type, prefix: str) -> set[str]:
    import typing

    keys = set()
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        path = f"{prefix}{f.name}"
        keys.add(path)
        tp = hints[f.name]
        if isinstance(tp, type) and dataclasses.is_dataclass(tp) and tp is not SpeedBandConfig:
            keys |= _schema_keys_typed(tp, path + ".")
    return keys


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "planner.yaml").write_text("planning:\n  frenet:\n    dt: 0.3\n")
    with pytest.raises(ConfigError, match=r"planning\.frenet: unknown key\(s\) \['dt'\]"):
        load_config(tmp_path)


def test_wrong_type_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "planner.yaml").write_text("planning:\n  frenet:\n    dt_s: fast\n")
    with pytest.raises(ConfigError, match=r"planning\.frenet\.dt_s: expected number"):
        load_config(tmp_path)


def test_range_validation_names_the_section(tmp_path: Path) -> None:
    (tmp_path / "planner.yaml").write_text("planning:\n  frenet:\n    dt_s: -1\n")
    with pytest.raises(ConfigError, match=r"planning\.frenet: dt_s must be > 0"):
        load_config(tmp_path)


def test_target_speed_above_max_speed_is_rejected() -> None:
    # every candidate would fail the max_speed check and the planner could never succeed
    with pytest.raises(ConfigError, match=r"planning\.frenet: sampled target speeds"):
        load_config(CONFIGS, "sim", overrides=parse_override("planning.frenet.max_speed_mps=3.0"))
    cfg = load_config(
        CONFIGS,
        "sim",
        overrides={
            "planning": {
                "frenet": {
                    "max_speed_mps": 3.0,
                    "target_speed_mps": 2.5,
                    "initial_speed_mps": 2.5,
                }
            }
        },
    )
    assert cfg.planning.frenet.max_speed_mps == 3.0


def test_duplicate_section_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "planner.yaml").write_text("control: {}\n")
    (tmp_path / "controller.yaml").write_text("control: {}\n")
    with pytest.raises(ConfigError, match="defined in both"):
        load_config(tmp_path)


def test_unknown_profile(tmp_path: Path) -> None:
    (tmp_path / "profiles").mkdir()
    with pytest.raises(ConfigError, match="unknown profile"):
        load_config(tmp_path, "track_day")


def test_overrides_and_enum_parsing() -> None:
    cfg = load_config(
        CONFIGS,
        "sim",
        overrides=parse_override("planning.frenet.initial_speed_mode=measured"),
    )
    assert cfg.planning.frenet.initial_speed_mode is InitialSpeedMode.MEASURED


def test_from_dict_requires_mapping() -> None:
    with pytest.raises(ConfigError, match="expected a mapping"):
        from_dict(FrenetConfig, [1, 2])


def test_speed_band_levels() -> None:
    band = SpeedBandConfig(8.0, 10.0, 10, 9, 4)
    assert [band.level(v) for v in (0.0, 7.99, 8.0, 9.9, 10.0, 15.0)] == [10, 10, 9, 9, 4, 4]


def test_resolve_relative_paths(tmp_path: Path) -> None:
    cfg = StackConfig(base_dir=tmp_path)
    assert cfg.resolve("a/b.txt") == tmp_path / "a" / "b.txt"
    assert cfg.resolve("/abs/x") == Path("/abs/x")
