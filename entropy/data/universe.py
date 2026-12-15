"""Live S&P 500 universe from iShares IVV daily holdings (CRSP membership is research-only)."""
from __future__ import annotations

import datetime as dt
import io

import pandas as pd

IVV_URL = ("https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf/1467271812596.ajax"
           "?fileType=csv&fileName=IVV_holdings&dataType=fund")


def to_ibkr_symbol(ticker: str) -> str:
    """iShares writes share classes as ``BRK.B``; IBKR uses ``BRK B``."""
    return ticker.strip().replace(".", " ").replace("/", " ")


def parse_ivv_csv(text: str) -> pd.DataFrame:
    """Equity rows of an IVV holdings CSV -> columns ticker (IBKR form), name, sector, weight (%).
    ``attrs["as_of"]`` holds the holdings date as YYYY-MM-DD."""
    lines = text.lstrip("\ufeff").splitlines()
    as_of = None
    for line in lines:
        if line.startswith("Fund Holdings as of"):
            raw = line.split(",", 1)[1].strip().strip('"')
            as_of = dt.datetime.strptime(raw, "%b %d, %Y").date().isoformat()
            break
    start = next(i for i, line in enumerate(lines) if line.startswith("Ticker,"))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:end])), thousands=",")
    df = df[df["Asset Class"] == "Equity"]
    out = pd.DataFrame({"ticker": df["Ticker"].astype(str).map(to_ibkr_symbol),
                        "name": df["Name"], "sector": df["Sector"],
                        "weight": pd.to_numeric(df["Weight (%)"], errors="coerce")}).reset_index(drop=True)
    out.attrs["as_of"] = as_of
    return out


def fetch_ivv(url: str = IVV_URL, timeout: float = 30.0) -> pd.DataFrame:
    """Download and parse today's IVV holdings."""
    import requests  # live extra

    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (entropy)"})
    resp.raise_for_status()
    return parse_ivv_csv(resp.text)
