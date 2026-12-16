# EntroPy Alpha — deviations from the Step-0 protocol

Each row records a change to a rule in `protocol.json` / `PROTOCOL.md`, when it was made, and whether
any model result existed at the time.

| # | Date (UTC) | Rule in the protocol | Change | Why | Results seen before the change? |
|---|---|---|---|---|---|
| 1 | 2026-12-16 | Training and validation rows are restricted to the trading universe (size, price, `dolvol_126d` ≥ $1M). | Training, validation and the within-month ranks use the **model universe**: CRSP-linked names in the small/large/mega size groups with price ≥ $5. The trading universe is unchanged and is carried as the `in_trading` flag; only flagged names are ever traded or reported. | The $1M floor is nominal. It kept 129 of 1,860 size-qualified names in 1972 and 769 of 2,095 in 1990, and about 500 names a year in the 1970s–80s have no dollar-volume figure at all. Training months fell to 69–750 names. The size groups already exclude micro and nano caps, which was the intent of the restriction. | No. Only data pulls and the panel build had run. |
| 2 | 2026-12-16 | Sectors come from JKP `gics`, falling back to Compustat `co_hgic` history. | A third fallback maps the Fama-French 49 industry (JKP `ff49`, available for every row) to a GICS sector (`alpha/panel.py: FF49_TO_GICS`). | GICS is missing for every row through 1995 (Compustat GICS history starts about 1999), which would leave the 1995–1999 DEV years without sector neutrality or sector risk factors. | No. |
| 3 | 2026-12-16 | The universe uses JKP rows. | Rows without a CRSP PERMNO (18,844 JKP US rows) are excluded. | They cannot be marked to market from CRSP daily data. | No. |
