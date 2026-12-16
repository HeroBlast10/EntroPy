"""Alternative-data families borrowed from the owner's BD take-home (v1 preregistered definitions).

Only the analyst, options and short-lending families are used; BD's technical and fundamental
families overlap JKP characteristics and are dropped (plan-level decision).
"""
from __future__ import annotations

ALT_SIGNALS: tuple[tuple[str, str, int], ...] = (
    ("rev_breadth_20d", "analyst", 1),
    ("rev_breadth_60d", "analyst", 1),
    ("rev_mag_20d", "analyst", 1),
    ("sue_ibes", "analyst", 1),
    ("ear_3d", "analyst", 1),
    ("rec_chg_60d", "analyst", 1),
    ("iv_pc_spread", "options", 1),
    ("iv_skew", "options", -1),
    ("iv_rv_spread", "options", -1),
    ("iv_skew_chg_20d", "options", -1),
    ("short_util", "short_lending", -1),
    ("short_fee", "short_lending", -1),
    ("short_util_chg_20d", "short_lending", -1),
    ("short_sir", "short_lending", -1),
)
FAMILIES: tuple[str, ...] = ("analyst", "options", "short_lending")

__all__ = ["ALT_SIGNALS", "FAMILIES"]
