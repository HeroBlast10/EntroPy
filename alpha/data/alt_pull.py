"""Alternative data and spreads: TAQ (monthly spreads), Markit (month-end lending), IBES, OptionMetrics.

SQL follows the owner's BD take-home ingest (``src/wrds_ingest.py``), aggregated on the server where
the cost model only needs monthly values. Units, checked against BD's pulled data: TAQ
``effectivespread_percent_dw`` is a fraction (median about 0.0005), Markit ``indicativefee`` is a decimal
annual rate, Markit ``utilisation`` is in percent.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.store import update_manifest, write_parquet_atomic
from alpha.data.wrds import pull_by_year

log = logging.getLogger(__name__)

ALT_START = "2001-06-01"
ALT_END = "2025-12-31"


def taq_query(year: int) -> str:
    """Monthly mean effective and quoted half-spreads (fractions) per PERMNO for one year."""
    return (
        "SELECT l.permno, date_trunc('month', i.date)::date AS month, "
        "AVG(0.5 * i.effectivespread_percent_dw)::double precision AS eff_half_spread, "
        "AVG(0.5 * i.quotedspread_percent_tw)::double precision AS quoted_half_spread "
        f"FROM taqmsec.wrds_iid_{int(year)} i JOIN wrdsapps_link_crsp_taqm.taqmclink l "
        "ON i.date = l.date AND i.sym_root = l.sym_root "
        "AND COALESCE(i.sym_suffix, '') = COALESCE(l.sym_suffix, '') "
        "WHERE l.permno = ANY(%s) GROUP BY 1, 2")


def markit_query(year: int) -> str:
    """Last Markit record of each month per CUSIP8 (fee, utilisation, DCBS, short loan value)."""
    return (
        "WITH d AS (SELECT LEFT(cusip, 8) AS cusip8, datadate, "
        "AVG(indicativefee)::double precision AS fee, AVG(utilisation)::double precision AS utilisation, "
        "AVG(dcbs)::double precision AS dcbs, SUM(shortloanvalue)::double precision AS shortloanvalue "
        f"FROM markit_msf_analytics_eqty_amer.amereqty{int(year)} "
        "WHERE LEFT(cusip, 8) = ANY(%s) GROUP BY 1, 2) "
        "SELECT DISTINCT ON (cusip8, date_trunc('month', datadate)) cusip8, "
        "date_trunc('month', datadate)::date AS month, datadate, fee, utilisation, dcbs, shortloanvalue "
        "FROM d ORDER BY cusip8, date_trunc('month', datadate), datadate DESC")


def cusip_map(crsp_daily: pd.DataFrame) -> pd.DataFrame:
    """CUSIP8 at each PERMNO's last trading day of each month (month = first calendar day)."""
    df = crsp_daily[["permno", "date", "cusip"]].dropna(subset=["cusip"]).sort_values(["permno", "date"])
    df = df.assign(month=pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp())
    last = df.groupby(["permno", "month"], as_index=False).tail(1)
    return pd.DataFrame({"month": last["month"].to_numpy(), "cusip8": last["cusip"].astype(str).str[:8].to_numpy(),
                         "permno": last["permno"].astype("int64").to_numpy()})


def _optional_year(session: Any, sql: str, params: Sequence[Any], date_cols: Sequence[str],
                   label: str) -> pd.DataFrame:
    """Run a per-year query; a missing or unentitled yearly table yields an empty frame (logged)."""
    import psycopg2

    try:
        return session.query(sql, params, date_cols=date_cols)
    except psycopg2.Error as exc:
        session.conn().rollback()
        log.warning("%s unavailable (%s); recorded as empty", label, type(exc).__name__)
        return pd.DataFrame()


def _save(root: Path, name: str, frame: pd.DataFrame, source: str) -> Path:
    path = Path(root) / "raw" / f"{name}.parquet"
    update_manifest(root, name, {**write_parquet_atomic(frame, path), "source": source})
    return path


def pull_taq_monthly(session: Any, root: Path, by_year: Mapping[int, Sequence[int]]) -> Path:
    """Monthly TAQ half-spreads, 2003 onward (years without an entitled table come back empty)."""
    years = [y for y in sorted(by_year) if y >= 2003]
    frame = pull_by_year("taq", years, lambda y: _optional_year(
        session, taq_query(y), (list(by_year[y]),), ["month"], f"TAQ {y}"), Path(root) / "raw" / "parts" / "taq")
    return _save(root, "taq_monthly", frame, "taqmsec.wrds_iid_YYYY + taqmclink (monthly mean)")


def pull_markit_monthly(session: Any, root: Path, cusips_by_year: Mapping[int, Sequence[str]]) -> Path:
    """Month-end Markit lending records, 2002 onward."""
    years = [y for y in sorted(cusips_by_year) if y >= 2002]
    frame = pull_by_year("markit", years, lambda y: _optional_year(
        session, markit_query(y), (list(cusips_by_year[y]),), ["month", "datadate"], f"Markit {y}"),
        Path(root) / "raw" / "parts" / "markit")
    return _save(root, "markit_monthly", frame, "markit_msf_analytics_eqty_amer.amereqtyYYYY (month-end)")


def pull_ibes(session: Any, root: Path, permnos: Sequence[int]) -> list[Path]:
    """IBES link plus unadjusted EPS detail, actuals and recommendations (BD columns), by year."""
    root = Path(root)
    link = session.query("SELECT permno, ticker, sdate, edate, score FROM wrdsapps_link_crsp_ibes.ibcrsphist "
                         "WHERE permno = ANY(%s) AND score <= 1", (list(permnos),), date_cols=["sdate", "edate"])
    tickers = sorted(link["ticker"].dropna().astype(str).unique().tolist())
    years = range(2001, 2026)
    specs = {
        "ibes_detu": ("SELECT ticker, fpi, fpedats, anndats, anntims, actdats, acttims, analys, value, curr "
                      "FROM ibes.detu_epsus WHERE ticker = ANY(%s) AND measure = 'EPS' AND fpi IN ('1','2','6') "
                      "AND anndats BETWEEN %s AND %s"),
        "ibes_actu": ("SELECT ticker, pends, pdicity, anndats, anntims, actdats, acttims, value, curr_act "
                      "FROM ibes.actu_epsus WHERE ticker = ANY(%s) AND measure = 'EPS' AND pdicity = 'QTR' "
                      "AND anndats BETWEEN %s AND %s"),
        "ibes_recddet": ("SELECT ticker, anndats, anntims, actdats, acttims, amaskcd, emaskcd, ireccd "
                         "FROM ibes.recddet WHERE ticker = ANY(%s) AND anndats BETWEEN %s AND %s"),
    }
    paths = [_save(root, "ibes_link", link, "wrdsapps_link_crsp_ibes.ibcrsphist")]
    for name, sql in specs.items():
        def fetch(y: int, sql: str = sql) -> pd.DataFrame:
            lo, hi = max(ALT_START, f"{y}-01-01"), f"{y}-12-31"
            return session.query(sql, (tickers, lo, hi), date_cols=["anndats", "actdats"])
        frame = pull_by_year(name, years, fetch, root / "raw" / "parts" / name)
        for col in ("anntims", "acttims"):
            if col in frame:
                frame[col] = frame[col].astype(str)
        paths.append(_save(root, name, frame, sql.split("FROM ")[1].split(" ")[0]))
    return paths


def optionm_query(year: int) -> str:
    """30-day implied vols at put 25/50 and call 50/25 delta (BD's surface points)."""
    pick = ("CASE WHEN count(*) FILTER (WHERE cp_flag='{cp}' AND delta={d}) = 1 "
            "THEN max(impl_volatility) FILTER (WHERE cp_flag='{cp}' AND delta={d}) END AS {name}")
    cols = ", ".join(pick.format(cp=cp, d=d, name=n) for cp, d, n in
                     (("P", -25, "put25"), ("P", -50, "put50"), ("C", 50, "call50"), ("C", 25, "call25")))
    return (f"SELECT secid, date, {cols} FROM optionm.vsurfd{int(year)} "
            "WHERE secid = ANY(%s) AND days = 30 AND delta IN (-25, -50, 25, 50) GROUP BY secid, date")


def pull_optionm(session: Any, root: Path, permnos: Sequence[int]) -> list[Path]:
    """OptionMetrics link and the daily 30-day surface points, 2002 onward."""
    root = Path(root)
    link = session.query("SELECT permno, secid, sdate, edate, score FROM wrdsapps_link_crsp_optionm.opcrsphist "
                         "WHERE permno = ANY(%s) AND score <= 1", (list(permnos),), date_cols=["sdate", "edate"])
    secids = sorted(int(s) for s in link["secid"].dropna().unique())
    frame = pull_by_year("optionm", range(2002, 2026), lambda y: _optional_year(
        session, optionm_query(y), (secids,), ["date"], f"OptionMetrics {y}"), root / "raw" / "parts" / "optionm")
    return [_save(root, "optionm_link", link, "wrdsapps_link_crsp_optionm.opcrsphist"),
            _save(root, "optionm_surface", frame, "optionm.vsurfdYYYY (30d, +-25/50 delta)")]
