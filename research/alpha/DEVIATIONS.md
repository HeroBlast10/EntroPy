# EntroPy Alpha — deviations from the Step-0 protocol

Each row records a change to a rule in `protocol.json` / `PROTOCOL.md`, when it was made, and whether
any model result existed at the time.

| # | Date (UTC) | Rule in the protocol | Change | Why | Results seen before the change? |
|---|---|---|---|---|---|
| 1 | 2026-12-16 | Training and validation rows are restricted to the trading universe (size, price, `dolvol_126d` ≥ $1M). | Training, validation and the within-month ranks use the **model universe**: CRSP-linked names in the small/large/mega size groups with price ≥ $5. The trading universe is unchanged and is carried as the `in_trading` flag; only flagged names are ever traded or reported. | The $1M floor is nominal. It kept 129 of 1,860 size-qualified names in 1972 and 769 of 2,095 in 1990, and about 500 names a year in the 1970s–80s have no dollar-volume figure at all. Training months fell to 69–750 names. The size groups already exclude micro and nano caps, which was the intent of the restriction. | No. Only data pulls and the panel build had run. |
| 2 | 2026-12-16 | Sectors come from JKP `gics`, falling back to Compustat `co_hgic` history. | A third fallback maps the Fama-French 49 industry (JKP `ff49`, available for every row) to a GICS sector (`alpha/panel.py: FF49_TO_GICS`). | GICS is missing for every row through 1995 (Compustat GICS history starts about 1999), which would leave the 1995–1999 DEV years without sector neutrality or sector risk factors. | No. |
| 3 | 2026-12-16 | The universe uses JKP rows. | Rows without a CRSP PERMNO (18,844 JKP US rows) are excluded. | They cannot be marked to market from CRSP daily data. | No. |
| 4 | 2026-12-16 | Ridge solves `(X'X + αI) b = X'y` with α ∈ {1, 10, 100, 1000}. | The penalty is scaled per observation: `(X'X/n + (α/1000) I) b = X'y/n`, so the same grid spans penalties 0.001–1 per observation. On the demeaned target the largest value (α = 1000) is chosen in every fold, so the grid boundary binds there. | With about one million training rows, the raw α values are negligible next to `X'X`, so every grid point gave the same fit. | No. Made while implementing the model (plan Task 10), before any fit. |
| 5 | 2026-12-16 | ADV is the 20-day median of CRSP dollar volume. | CRSP NASDAQ share volume is divided by the Gao and Ritter (2010) factors before 2004 (2.0 before February 2001, 1.8 for the rest of 2001, 1.6 for 2002–2003), using the primary-exchange history in `crsp.stksecurityinfohist`. This lowers ADV for NASDAQ names, which raises modeled impact and tightens the 20% (position) and 10% (trade) ADV caps. | CRSP NASDAQ volume before 2004 counts dealer trades on both sides, roughly doubling volume relative to exchange-listed names. Raised by the pre-freeze code review. | **Yes.** All 39 DEV trials had been run. The change can only raise costs and tighten caps; all 39 trials are re-run under the same trial identities, so N stays 39. |

## Corrections after DEV results (implementation bugs, not rule changes)

The pre-freeze code review (2026-12-16) found defects in code that ran the first pass of the 39 DEV
trials. Each was fixed test-first, and every trial was re-run with the corrected code under the same
trial identity (N stays 39; the log keeps both runs, and selection, DSR and PBO use the newest).

- **Volatility target.** The γ search stopped as soon as the gross cap bound below the 10% target and
  carried γ from month to month, so the book ran at 5–9% ex-ante volatility and depended on its start
  date. It now follows the protocol: a bracketed search from the same start every month, returning
  γ_min when even it cannot reach the target.
- **Halted names.** A target for a name that could not trade on its execution day was dropped until the
  next monthly signal; it now executes on the first tradable day.
- **Added diagnostics** (no effect on the frozen configuration): a 150 bp half-spread cap instead of
  50 bp, and a hard-to-borrow proxy before Markit coverage (bottom market-cap quintile cannot add
  shorts and pays 5% a year, 1995 to April 2002).

