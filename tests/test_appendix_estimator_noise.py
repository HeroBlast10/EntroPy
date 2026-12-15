"""The retained estimator-noise appendix must reproduce its committed summary exactly."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")

APPENDIX = Path(__file__).resolve().parents[1] / "research" / "appendix_estimator_noise"


def test_study_reproduces_committed_summary():
    from research.appendix_estimator_noise.study import evaluate

    protocol = json.loads((APPENDIX / "protocol_20261103.json").read_text(encoding="utf-8"))
    result = evaluate(protocol)
    committed = pd.read_csv(APPENDIX / "summary.csv")

    assert list(result["estimator"]) == list(committed["estimator"])
    np.testing.assert_allclose(result["shift_over_null_sd"], committed["shift_over_null_sd"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["null_sd"], committed["null_sd"], rtol=0, atol=1e-12)
