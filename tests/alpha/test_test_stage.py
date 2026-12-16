"""One-shot TEST stage: locked without the unlock token; published outputs cannot silently change."""
from __future__ import annotations

from pathlib import Path

import pytest

from alpha.oos import publish, run_test
from alpha.protocol import Gate, LockError
from alpha.settings import Settings, SplitCfg


def test_test_stage_refuses_without_unlock() -> None:
    with pytest.raises(LockError):
        run_test(Settings(stage="test"), Gate.dev(SplitCfg()), "market_full.npz")


def test_publish_keeps_identical_and_refuses_changed(tmp_path: Path) -> None:
    final = tmp_path / "test"
    for content in ("a,b\n1,2\n", "a,b\n1,2\n"):
        staging = tmp_path / "staging"
        staging.mkdir()
        (staging / "ladder.csv").write_text(content, encoding="utf-8")
        publish(staging, final)
    assert (final / "ladder.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "ladder.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differ"):
        publish(staging, final)
