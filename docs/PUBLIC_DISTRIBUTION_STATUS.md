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

The final public suite passed **432 tests** from a separate clean snapshot,
including the two new distribution-boundary regressions. The new
package cannot import the excluded model backends, and the public factor
walk-forward join rejects unknown eligibility. The public rebuild dry run
contains only dataset, factors, evaluation and backtest stages. Documentation
links and retained text/notebook sources were scanned for removed references.

The package was built without the original Git history or generated build
cache. Excluded paths were absent from the wheel and source archive, and no
images from the isolated notebook appeared in the retained public notebooks.

## Repository history

Removing a file from a new commit does not remove it from older commits,
branches, tags, existing clones or copies. Original development history is
retained privately for recovery. A fresh source snapshot and a second candidate
with filtered engineering history were prepared and checked.

After explicit owner confirmation, candidate `a661b37` replaced remote `main`
and the old development branch was deleted in one atomic update with exact
expected-ref leases. A new remote clone matched the tested public tree. The
filtered history retained 41 commits before this status update; 521 historical
text blobs were scanned for identified restricted references. Workspace `main`
now follows the sanitized remote.

This removes identified material from the published branch histories. It does
not erase other people's clones, external caches or forks.

## Temporary access restriction

The repository was temporarily made **private** after owner approval. Anonymous
repository metadata returned 404, but a removed file's old raw URL still
returned 200, including a fresh query-string request. No response body was
downloaded during these checks. History isolation and privatization therefore
do not establish complete cache/object removal.

A private Support request draft records the old references and observed
statuses without republishing their links here. It has not been submitted.
Republishing is deferred while GitHub's retained-object/cache handling remains
unresolved. GitHub documents this distinction in its
[sensitive-data removal guide](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository#fully-removing-the-data-from-github).
