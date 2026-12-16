"""JKP characteristics (Jensen, Kelly & Pedersen) from ``contrib_global_factor.global_factor``.

The 153 characteristic names below were checked against the WRDS table on 2026-12-15. Every pull
uses the JKP main-observation filter (common stock, primary security, main observation, main
exchange); values always travel as query parameters.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from alpha.data.store import update_manifest, write_parquet_atomic
from alpha.data.wrds import pull_by_year

TABLE = "contrib_global_factor.global_factor"
BASE_FILTER = "common=1 AND primary_sec=1 AND obs_main=1 AND exch_main=1"

_CHAR_BLOCK = """
age aliq_at aliq_mat ami_126d at_be at_gr1 at_me at_turnover be_gr1a be_me beta_60m beta_dimson_21d
betabab_1260d betadown_252d bev_mev bidaskhl_21d capex_abn capx_gr1 capx_gr2 capx_gr3 cash_at chcsho_12m
coa_gr1a col_gr1a cop_at cop_atl1 corr_1260d coskew_21d cowc_gr1a dbnetis_at debt_gr3 debt_me dgp_dsale
div12m_me dolvol_126d dolvol_var_126d dsale_dinv dsale_drec dsale_dsga earnings_variability ebit_bev ebit_sale
ebitda_mev emp_gr1 eq_dur eqnetis_at eqnpo_12m eqnpo_me eqpo_me f_score fcf_me fnl_gr1a gp_at gp_atl1 ival_me
inv_gr1 inv_gr1a iskew_capm_21d iskew_ff3_21d iskew_hxz4_21d ivol_capm_21d ivol_capm_252d ivol_ff3_21d
ivol_hxz4_21d kz_index lnoa_gr1a lti_gr1a market_equity mispricing_mgmt mispricing_perf ncoa_gr1a ncol_gr1a
netdebt_me netis_at nfna_gr1a ni_ar1 ni_be ni_inc8q ni_ivol ni_me niq_at niq_at_chg1 niq_be niq_be_chg1 niq_su
nncoa_gr1a noa_at noa_gr1a o_score oaccruals_at oaccruals_ni ocf_at ocf_at_chg1 ocf_me ocfq_saleq_std op_at
op_atl1 ope_be ope_bel1 opex_at pi_nix ppeinv_gr1a prc prc_highprc_252d qmj qmj_growth qmj_prof qmj_safety rd_me
rd_sale rd5_at resff3_12_1 resff3_6_1 ret_1_0 ret_12_1 ret_12_7 ret_3_1 ret_6_1 ret_9_1 ret_60_12 rmax1_21d
rmax5_21d rmax5_rvol_21d rskew_21d rvol_21d sale_bev sale_emp_gr1 sale_gr1 sale_gr3 sale_me saleq_gr1 saleq_su
seas_1_1an seas_1_1na seas_11_15an seas_11_15na seas_16_20an seas_16_20na seas_2_5an seas_2_5na seas_6_10an
seas_6_10na sti_gr1a taccruals_at taccruals_ni tangibility tax_gr1a turnover_126d turnover_var_126d z_score
zero_trades_126d zero_trades_21d zero_trades_252d
"""
CHARS: tuple[str, ...] = tuple(_CHAR_BLOCK.split())

META_COLS = ("id", "permno", "gvkey", "eom", "excntry", "me", "size_grp", "gics", "ff49", "ret_exc",
             "ret_exc_lead1m")

MSCI_DEVELOPED_EX_US = ("AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU", "HKG", "IRL", "ISR", "ITA",
                        "JPN", "NLD", "NZL", "NOR", "PRT", "SGP", "ESP", "SWE", "CHE", "GBR")


def jkp_query(year: int, countries: Sequence[str], size_groups: Sequence[str]) -> tuple[str, tuple[Any, ...]]:
    """SQL and parameters for one calendar year of month-end rows."""
    cols = ", ".join((*META_COLS, *CHARS))
    sql = (f"SELECT {cols} FROM {TABLE} WHERE {BASE_FILTER} "
           "AND excntry = ANY(%s) AND size_grp = ANY(%s) AND eom BETWEEN %s AND %s")
    return sql, (list(countries), list(size_groups), f"{year}-01-01", f"{year}-12-31")


def pull_jkp(session: Any, root: Path, countries: Sequence[str] = ("USA",),
             years: Iterable[int] = range(1971, 2026),
             size_groups: Sequence[str] = ("small", "large", "mega"), name: str = "jkp_us") -> Path:
    """Pull JKP rows year by year (resumable) into ``root/raw/<name>.parquet``."""
    root = Path(root)

    def fetch(year: int) -> Any:
        sql, params = jkp_query(year, countries, size_groups)
        return session.query(sql, params, date_cols=["eom"])

    frame = pull_by_year(name, years, fetch, root / "raw" / "parts" / name)
    path = root / "raw" / f"{name}.parquet"
    info = write_parquet_atomic(frame, path)
    update_manifest(root, name, {**info, "source": TABLE, "countries": list(countries),
                                 "size_groups": list(size_groups)})
    return path


def holdout_countries(session: Any, min_count: int = 150, eom: str = "2010-12-31") -> list[str]:
    """Preregistered holdout rule: MSCI developed ex-US markets with >= ``min_count`` stocks
    (small/large/mega) at ``eom``. Counts only; no returns are read."""
    sql = (f"SELECT excntry, count(*) AS n FROM {TABLE} WHERE {BASE_FILTER} "
           "AND eom = %s AND size_grp = ANY(%s) AND excntry = ANY(%s) GROUP BY 1")
    counts = session.query(sql, (eom, ["small", "large", "mega"], list(MSCI_DEVELOPED_EX_US)))
    keep = counts[counts["excntry"].isin(MSCI_DEVELOPED_EX_US) & (counts["n"] >= min_count)]
    return sorted(keep["excntry"].astype(str))
