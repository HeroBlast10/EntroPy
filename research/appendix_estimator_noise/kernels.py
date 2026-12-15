"""Spectral-entropy and R/S Hurst kernels from EntroPy v1 (entropy_hurst.py lines 22-173),
copied verbatim so the estimator-noise appendix reproduces without the v1 package.
The v1 file credits these kernels as ported from TradeX ``signal_factors.py``.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _rolling_spectral_entropy(returns, window):
    """Rolling spectral entropy via normalised periodogram.

    For each rolling window of *returns*, compute the power spectral density
    via squared DFT magnitudes, normalise to a probability distribution,
    and return the Shannon entropy divided by log(N) so the result lies in
    [0, 1] (1 = white noise, 0 = perfectly periodic).
    """
    n = len(returns)
    out = np.empty(n)
    out[:window - 1] = np.nan

    # The basis is constant across windows. Avoid billions of repeated
    # trigonometric calls on a CRSP panel without changing the periodogram.
    half = window // 2
    cosine = np.empty((half, window))
    sine = np.empty((half, window))
    for k in range(half):
        for t in range(window):
            angle = 2.0 * np.pi * k * t / window
            cosine[k, t] = np.cos(angle)
            sine[k, t] = np.sin(angle)

    for i in range(window - 1, n):
        seg = returns[i - window + 1:i + 1]
        if not np.isfinite(seg).all():
            out[i] = np.nan
            continue

        # Manual DFT (Numba-safe — no np.fft)
        N = len(seg)
        half = N // 2
        psd = np.empty(half)
        for k in range(half):
            re = 0.0
            im = 0.0
            for t in range(N):
                re += seg[t] * cosine[k, t]
                im -= seg[t] * sine[k, t]
            psd[k] = re * re + im * im

        # Normalise to probability distribution
        total = 0.0
        for k in range(half):
            total += psd[k]

        if total < 1e-30:
            out[i] = np.nan
            continue

        entropy = 0.0
        for k in range(half):
            p = psd[k] / total
            if p > 1e-30:
                entropy -= p * np.log(p)

        # Normalise by max entropy = log(half)
        max_ent = np.log(float(half))
        out[i] = entropy / max_ent if max_ent > 0.0 else np.nan

    return out


@njit(cache=True)
def _rolling_hurst(returns, window):
    """Rolling Hurst exponent via rescaled-range (R/S) analysis.

    Uses sub-intervals of sizes [8, 16, 32, ...] up to window//2
    and fits log(R/S) vs log(n) via OLS to obtain the Hurst exponent.
    """
    n = len(returns)
    out = np.empty(n)
    out[:window - 1] = np.nan

    for i in range(window - 1, n):
        seg = returns[i - window + 1:i + 1]
        W = len(seg)

        # Collect (log_n, log_rs) pairs for OLS
        max_pairs = 20
        log_ns = np.empty(max_pairs)
        log_rs = np.empty(max_pairs)
        count = 0

        size = 8
        while size <= W // 2 and count < max_pairs:
            num_blocks = W // size
            rs_sum = 0.0
            valid_blocks = 0

            for b in range(num_blocks):
                block = seg[b * size:(b + 1) * size]

                # Mean
                mean = 0.0
                for j in range(size):
                    mean += block[j]
                mean /= size

                # Cumulative deviation and std
                cum = 0.0
                cum_min = 1e30
                cum_max = -1e30
                ss = 0.0
                for j in range(size):
                    dev = block[j] - mean
                    cum += dev
                    if cum < cum_min:
                        cum_min = cum
                    if cum > cum_max:
                        cum_max = cum
                    ss += dev * dev

                std = np.sqrt(ss / size)
                if std > 1e-15:
                    rs_sum += (cum_max - cum_min) / std
                    valid_blocks += 1

            if valid_blocks > 0:
                log_ns[count] = np.log(float(size))
                log_rs[count] = np.log(rs_sum / valid_blocks)
                count += 1

            size *= 2

        if count < 2:
            out[i] = np.nan
            continue

        # OLS: slope of log(R/S) vs log(n)
        sx = 0.0; sy = 0.0; sxx = 0.0; sxy = 0.0
        for j in range(count):
            sx += log_ns[j]
            sy += log_rs[j]
            sxx += log_ns[j] * log_ns[j]
            sxy += log_ns[j] * log_rs[j]

        denom = count * sxx - sx * sx
        if abs(denom) < 1e-30:
            out[i] = np.nan
        else:
            out[i] = (count * sxy - sx * sy) / denom

    return out


# ===================================================================
# Helper
# ===================================================================

