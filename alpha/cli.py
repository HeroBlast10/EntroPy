"""Hydra command line: ``python -m alpha stage=<name> [overrides]``."""
from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig

from alpha.settings import load_settings

log = logging.getLogger(__name__)


@hydra.main(config_path="../conf/alpha", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Resolve settings and run the requested stage."""
    settings = load_settings(cfg)
    raise SystemExit(f"stage {settings.stage!r} is not implemented yet")
