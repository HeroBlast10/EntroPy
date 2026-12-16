"""The 13 JKP themes (``conf/alpha/themes.yaml``): a partition of the 153 characteristics."""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from alpha.settings import CONF_DIR

THEMES_PATH = CONF_DIR / "themes.yaml"


def load_themes(path: Path = THEMES_PATH) -> dict[str, list[str]]:
    """Theme name -> member characteristics."""
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    assert isinstance(raw, dict)
    return {str(k): [str(c) for c in v] for k, v in raw.items()}
