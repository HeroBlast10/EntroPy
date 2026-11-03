# Finite-window noise in EntroPy's entropy and Hurst estimators

Date: 2026-11-03. This is a simulation note about the existing estimators, not a
new trading strategy. Code: [`study_estimator_noise.py`](../scripts/study_estimator_noise.py).
The [protocol](estimator_noise_protocol_20261103.json) was written before this
run; its ID and timestamps are preserved in the [run metadata](assets/estimator_noise_20261103/run.json).
The previous Claude conversation had already reported an exploratory 60-day
simulation. This registration therefore records a reproducible follow-up and
the 252-session comparison; it is not an untouched first test of the 60-day idea.

## Question and experiment

Short-window spectral entropy and rescaled-range (R/S) Hurst features had weak
historical predictive results in this project. One possible explanation is
estimation noise: a population change might be small compared with the spread
of estimates across equally generated finite windows. This experiment measures
that sensitivity under a controlled return process. It does not establish why
the features failed in actual equities.

For each window length, 60 and 252 observations, the script generated 2,000
independent Gaussian paths with NumPy seed 17. Each path started with a unit
normal observation and followed

`x[t] = phi*x[t-1] + sqrt(1-phi^2)*epsilon[t]`,

where innovations were independent unit normals and phi was 0 or 0.1. This
initialization preserves stationary unit marginal variance. The two phi values
used paired innovations within each window length; different window lengths
used distinct draws. That pairing improves Monte Carlo precision for the
estimated mean difference without reducing the cross-path estimator noise.

Each path was passed through the repository's actual Numba kernel, retaining
its final estimate. Spectral entropy used the kernel's half-spectrum DFT power
distribution, including its DC bin, normalized by the log of the number of
bins. The existing R/S kernel averaged block ranges divided by within-block
standard deviation, then regressed log R/S against log block size. At window
60, permitted sizes were only 8 and 16: its reported slope was based on two
points. At 252, sizes were 8, 16, 32 and 64.

The predeclared estimand was the mean response to phi=0.1 divided by the
estimator's cross-path standard deviation at phi=0. No parameters were searched
and both estimators and both windows are reported. The hypothesis was that a
longer window would increase the absolute standardized response.

## Results

| Estimator | Window | Mean at phi=0 | SD at phi=0 | Mean shift at phi=0.1 | Shift / null SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spectral entropy | 60 | 0.87742 | 0.02871 | −0.00314 | −0.109 |
| R/S Hurst | 60 | 0.61481 | 0.17376 | +0.03113 | +0.179 |
| Spectral entropy | 252 | 0.91275 | 0.00990 | −0.00198 | −0.200 |
| R/S Hurst | 252 | 0.58533 | 0.06300 | +0.02371 | +0.376 |

At 60 observations, the controlled autocorrelation changed the average entropy
estimate by about 0.11 of its cross-path standard deviation and the average
Hurst estimate by about 0.18. These are small per-window responses even though
the mean response is resolved accurately across 2,000 simulated paths. A precise
Monte Carlo average should not be confused with a precise estimate for one
stock on one date.

Both estimators had larger absolute standardized responses at 252 observations,
matching the descriptive preregistered hypothesis. The absolute raw response
actually shrank; the improvement came from a larger reduction in the null
standard deviation. This distinction matters when proposing longer windows.
The Hurst mean on independent noise also varied substantially with window
length, so fixed thresholds would need calibration to the implemented estimator.

The [complete summary](assets/estimator_noise_20261103/summary.csv) retains paired
Monte Carlo standard errors and normal-approximation 95% intervals for all four
mean shifts. Those intervals describe simulation error of the paired mean,
not confidence intervals for market alpha or for an individual Hurst estimate.

## Interpretation and reproducibility

The observations support finite-window noise as a plausible constraint on these
features. They do not show that stock rankings contain only noise, identify a
causal explanation of the historical IC, or establish that longer windows,
intraday sampling or pooled estimation would improve net returns. Those claims
require separate market-data tests with their own timing, multiplicity and cost
controls. The implemented spectral entropy is not an unbiased estimator whose
finite white-noise expectation must be exactly one.

To reproduce from the repository root:

```bash
python scripts/study_estimator_noise.py run --protocol docs/estimator_noise_protocol_20261103.json --output data/research/estimator_noise_reproduction
```

The command verifies protocol and source hashes and refuses to overwrite an
existing summary. The checked-in aggregate CSV is the result of the first
registered run. The study uses synthetic Gaussian observations, contains no
licensed market records, and does not alter the frozen paper strategy.
