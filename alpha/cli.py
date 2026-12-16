"""Hydra command line: ``python -m alpha stage=<name> [overrides]``."""
from __future__ import annotations

import hydra
from omegaconf import DictConfig

from alpha.settings import CONF_DIR, load_settings
from alpha.stages import run_stage


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Resolve settings and run the requested stage."""
    run_stage(load_settings(cfg))
