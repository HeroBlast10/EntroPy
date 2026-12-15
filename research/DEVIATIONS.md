# Deviations from the preregistration

| # | Date | Commit | Change | Effect on results | Timing |
|---|---|---|---|---|---|
| 1 | 2026-12-15 | `288fee8` | `entropy/data/crsp.py`: SQL runs on the psycopg2 cursor instead of `wrds.raw_sql`. `wrds` 3.1.6 pins SQLAlchemy < 2, and pandas 3 rejects those connections in `read_sql`. Adds a rollback before the momentum-factor fallback query. | None. The same SQL returns the same rows; the strategy, evaluation and spec hash are unchanged. | After the local preregistration commit `53563f8`, before any push and before any real-data run. `PREREGISTRATION.json` was re-frozen in the same commit. |
