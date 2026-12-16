"""DEV trial grid, the preregistered selection rule, the DEV floor, and the freeze file.

Headline rule (protocol Step 0): the headline is L4, chosen a priori. Within each rung the frozen
configuration is the trial with the highest DEV net Sharpe at $100M (L5 on its alt_dev window); ties
go to the lower lambda_tc, then to the demeaned target.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import platform
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.explog import latest_trials, read_log
from alpha.protocol import file_sha256, tree_hash
from alpha.protocol_doc import DEV_FLOOR, LAMBDA_TC_GRID
from alpha.settings import Settings

TARGETS = ("demeaned", "rank_gauss")
DEV, ALT_DEV = (1995, 2015), (2005, 2015)
SELECT_NAV = 1e8


def _grid() -> list[dict[str, Any]]:
    grid = [{"rung": "L0", "target": "demeaned", "lambda_tc": lam, "w_alt": 0.0, "window": DEV}
            for lam in LAMBDA_TC_GRID]
    grid += [{"rung": r, "target": t, "lambda_tc": lam, "w_alt": 0.0, "window": DEV}
             for r in ("L1", "L2", "L3", "L4") for t in TARGETS for lam in LAMBDA_TC_GRID]
    grid += [{"rung": "L5", "target": t, "lambda_tc": lam, "w_alt": w, "window": ALT_DEV}
             for w in (0.25, 0.5) for t in TARGETS for lam in LAMBDA_TC_GRID]
    return grid


TRIAL_GRID: list[dict[str, Any]] = _grid()


def select_frozen(log: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Best DEV trial per rung under the preregistered rule."""
    trials = latest_trials(log)
    rows = []
    for _, r in trials.iterrows():
        cfg = json.loads(r["config_json"])
        want = "alt_dev" if r["rung"] == "L5" else "dev"
        if r["window"] != want or float(cfg.get("nav", 0)) != SELECT_NAV:
            continue
        run = json.loads(r["versions"]).get("run", "") if r["versions"] else ""
        rows.append({"rung": r["rung"], "config_hash": r["config_hash"], "net_sharpe": float(r["net_sharpe"]), "run": run,
                     "target": cfg.get("target", "demeaned"), "lambda_tc": float(cfg["portfolio"]["lambda_tc"]),
                     "w_alt": float(cfg["portfolio"].get("w_alt", 0.0)), "config": cfg})
    out: dict[str, dict[str, Any]] = {}
    if not rows:
        return out
    df = pd.DataFrame(rows)
    df["target_order"] = df["target"].map({t: i for i, t in enumerate(TARGETS)}).fillna(len(TARGETS))
    df = df.sort_values(["rung", "net_sharpe", "lambda_tc", "target_order"], ascending=[True, False, True, True])
    for rung, group in df.groupby("rung", sort=True):
        best = group.iloc[0].drop("target_order").to_dict()
        out[str(rung)] = best
    return out


def dev_floor_ok(selected: dict[str, dict[str, Any]]) -> bool:
    """True when the headline (L4) DEV net Sharpe at $100M reaches the preregistered floor."""
    return float(selected["L4"]["net_sharpe"]) >= DEV_FLOOR


FROZEN_GROUPS = ("splits", "universe", "portfolio", "costs", "eval")


def frozen_settings(settings: Settings) -> dict[str, Any]:
    """The settings groups TEST must reuse unchanged (per-rung knobs come from ``selected``)."""
    return json.loads(json.dumps({g: dataclasses.asdict(getattr(settings, g)) for g in FROZEN_GROUPS}, default=str))


def pin_files(paths: Iterable[Path]) -> dict[str, str]:
    """sha256 of each file, keyed by its POSIX path."""
    return {Path(p).as_posix(): file_sha256(Path(p)) for p in sorted(paths)}


def environment() -> dict[str, Any]:
    """Python version and installed package versions (the freeze's reproducibility record)."""
    from importlib import metadata

    pkgs = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": dict(sorted(pkgs.items()))}


def write_freeze(selected: dict[str, dict[str, Any]], log_path: Path, cuts: Sequence[str], out: Path,
                 code_roots: Sequence[Path] = (Path("alpha"), Path("conf/alpha")),
                 dev_summary: dict[str, Any] | None = None, settings: Settings | None = None,
                 pins: Mapping[str, str] | None = None, protocol: Path | None = None) -> str:
    """Write ``freeze.json`` (never overwritten; a re-freeze is a logged deviation) and return its sha256.

    The sha is the TEST unlock token; ``code_hash`` pins every ``*.py``/``*.yaml`` under ``code_roots``.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; a re-freeze must be logged in research/alpha/DEVIATIONS.md first")
    log_df = read_log(log_path)
    trials = latest_trials(log_df)
    dev = dev_summary or {}
    frozen = {
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "selected": selected, "headline": "L4", "cuts": list(cuts),
        "code_hash": tree_hash(code_roots), "n_trials": int(len(trials)),
        "trial_sharpes": [float(x) for x in trials["net_sharpe"].astype(float)],
        "dsr_l4": float(dev.get("dsr", {}).get("dsr", float("nan"))),
        "pbo": float(dev.get("pbo", {}).get("pbo", float("nan"))), "dev_summary": dev,
        "settings": frozen_settings(settings) if settings is not None else None,
        "inputs": {"preds": dict(pins or {})}, "environment": environment(),
        "protocol_sha": file_sha256(protocol) if protocol is not None and Path(protocol).exists() else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    return file_sha256(out)
