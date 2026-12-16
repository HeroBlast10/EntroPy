"""Stage dispatch: unknown stages are refused; the gate is locked unless ALPHA_UNLOCK is set."""
from __future__ import annotations

import pytest

from alpha.settings import Settings
from alpha.stages import make_gate, run_stage


def test_unknown_stage_rejected() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        run_stage(Settings(stage="nope"))


def test_unknown_pull_source_rejected() -> None:
    with pytest.raises(ValueError, match="unknown pull source"):
        run_stage(Settings(stage="pull", source="nope"))


def test_gate_defaults_to_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHA_UNLOCK", raising=False)
    assert not make_gate(Settings(stage="noop")).is_open
