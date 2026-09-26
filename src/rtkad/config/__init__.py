"""Configuration: typed schema (:mod:`.schema`) and strict YAML loader (:mod:`.loader`)."""

from rtkad.config.loader import load_config, parse_override
from rtkad.config.schema import StackConfig

__all__ = ["StackConfig", "load_config", "parse_override"]
