"""Reproduce the 2026-11-03 estimator-noise study (stationary Gaussian AR(1) paths).

The original registration, source hashes and run record are preserved at tag
``v1.0-research-freeze-r3``; this copy recomputes the same four results from the
retained protocol with the verbatim kernels in ``kernels.py``.

Usage: python -m research.appendix_estimator_noise.study
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.appendix_estimator_noise.kernels import _rolling_hurst, _rolling_spectral_entropy

HERE = Path(__file__).resolve().parent
ESTIMATORS = (("spectral_entropy", _rolling_spectral_entropy), ("hurst_rs", _rolling_hurst))


def evaluate(spec: dict) -> pd.DataFrame:
    """Paired Monte Carlo of the standardized response to phi=0.1 versus phi=0."""
    rng = np.random.default_rng(spec["seed"])
    rows = []
    for window in spec["windows"]:
        innovations = rng.standard_normal((spec["replications"], window))
        values = {}
        for phi in spec["ar_coefficients"]:
            series = innovations.copy()
            for j in range(1, window):
                series[:, j] = phi * series[:, j - 1] + np.sqrt(1 - phi ** 2) * innovations[:, j]
            for name, estimator in ESTIMATORS:
                values[(phi, name)] = np.array(
                    [estimator(np.ascontiguousarray(x), window)[-1] for x in series])
        for name, _ in ESTIMATORS:
            null, alternative = values[(0.0, name)], values[(0.1, name)]
            if not (np.isfinite(null).all() and np.isfinite(alternative).all()):
                raise ValueError("Nonfinite estimator output")
            shift = alternative - null
            se = shift.std(ddof=1) / np.sqrt(len(shift))
            rows.append({"estimator": name, "window": window, "replications": len(shift),
                         "null_mean": null.mean(), "null_sd": null.std(ddof=1),
                         "alternative_mean": alternative.mean(), "paired_mean_shift": shift.mean(),
                         "paired_mcse": se, "paired_mc95_low": shift.mean() - 1.96 * se,
                         "paired_mc95_high": shift.mean() + 1.96 * se,
                         "shift_over_null_sd": shift.mean() / null.std(ddof=1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    protocol = json.loads((HERE / "protocol_20261103.json").read_text(encoding="utf-8"))
    print(evaluate(protocol).to_string(index=False))
