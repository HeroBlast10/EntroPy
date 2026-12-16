"""The 13 JKP themes partition the 153 characteristics."""
from __future__ import annotations

from collections import Counter

from alpha.data.jkp import CHARS
from alpha.themes import load_themes


def test_themes_cover_all_chars_once() -> None:
    themes = load_themes()
    members = Counter(c for cols in themes.values() for c in cols)
    assert len(themes) == 13
    assert set(members) == set(CHARS) and max(members.values()) == 1
