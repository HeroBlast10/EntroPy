# Public distribution boundary

Updated 2026-11-03. Restricted research implementations and their dependency
closure have been removed from the public working tree, together with their
notebooks, parameter settings, reports and generated assets. Original files,
source attribution, an exact-byte inventory and a complete pre-isolation Git
bundle are retained only in ignored local storage. Nothing is restored by a
public import, installer or rebuild command.

The retained public project covers classic factor research, data/accounting
utilities, the ETF pilot, the synthetic estimator study and the human backtest
exercise. The public README and memo describe only that scope. Counts from the
earlier full private suite are not used to describe the public suite.

## Registration

The pre-isolation registration is retired and its Windows task disabled.
The public revision is registered separately in
`config/paper_freeze_public_20261103.json`; the protocol never overwrites an
earlier registration. No broker fills or forward return history are transferred
or invented during this change. See [forward protocol](FORWARD_PAPER_PROTOCOL.md).

Public registration ID:
`496820a6414e09c6e3a4dba5422f7b0f606c9b0f9d633d004267565afa22783e`.
Registered at 2026-11-03 11:16:08 UTC (19:16:08 Asia/Taipei).
The replacement read-only task is `EntroPy-Frozen-Paper-496820a6414e`, daily at
21:05 local time. The old task remains disabled. The strategy parameters are
unchanged, but registration and source identity are new.

## Local checks

The retained public suite passed 430 tests; a further targeted run passed
24 tests, including the two new distribution-boundary regressions. The new
package cannot import the excluded model backends, and the public factor
walk-forward join rejects unknown eligibility. The public rebuild dry run
contains only dataset, factors, evaluation and backtest stages. Documentation
links and retained text/notebook sources were scanned for removed references.

Final package and full-suite validation are also run from a separate fresh
public snapshot, without the original Git history or generated build cache.

## Repository history

Removing a file from a new commit does not remove it from older commits,
branches, tags, existing clones or copies. The development repository retains
its history privately for recovery. A separate public source snapshot is
prepared with fresh history so that it contains only the sanitized tree.
It has not been pushed to replace the existing remote repository.

Replacing existing remote branches/tags requires a deliberate publication
operation, with collaborators and old references accounted for. Until that
operation is performed, this local cleanup is not a claim that previously
published copies have been erased.
