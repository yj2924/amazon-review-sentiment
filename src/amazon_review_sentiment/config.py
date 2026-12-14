"""Load the project configuration (configs/config.yaml) instead of hard-coding parameters.

Values may contain environment variables such as ${ARS_BUCKET}; they are expanded when the
file is loaded, so the S3 bucket name is set on the machine and not stored in the code.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def _expand(value: Any) -> Any:
    """Expand ${VAR} in every string of a nested dict / list."""
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML configuration file and return it as a dictionary."""
    config_path = Path(path or os.environ.get("ARS_CONFIG") or DEFAULT_CONFIG)
    with open(config_path, encoding="utf-8") as f:
        return _expand(yaml.safe_load(f))
