"""
Universe construction.

Pulls the current S&P 500 constituents and their GICS sectors from Wikipedia.

IMPORTANT — survivorship bias:
This uses the *current* S&P 500, not point-in-time membership. Names that
were deleted from the index (typically after large drawdowns or bankruptcies)
are absent. This biases backtest Sharpe upward by an estimated 0.2-0.5.
The honest fix is CRSP S&P 500 membership data from WRDS. We document and
quantify this limitation in the README rather than hide it.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

LOG = logging.getLogger(__name__)

# Primary source: GitHub-hosted mirror (works without auth, no rate limits).
# Wikipedia blocks pandas/requests with 403 even with User-Agent.
GITHUB_CSV = (
    "https://raw.githubusercontent.com/datasets/"
    "s-and-p-500-companies/master/data/constituents.csv"
)
_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def fetch_sp500(cache_path: str | Path | None = None) -> pd.DataFrame:
    """
    Returns a DataFrame with columns [ticker, name, sector, industry].
    Caches to disk if cache_path is given.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            LOG.info(f"Loading universe from cache: {cache_path}")
            return pd.read_csv(cache_path)

    LOG.info(f"Fetching S&P 500 constituents from GitHub mirror")
    resp = requests.get(GITHUB_CSV, headers={"User-Agent": _UA}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))

    # column names can change; pick by content
    rename = {}
    for c in df.columns:
        cl = str(c).lower()
        if "symbol" in cl:
            rename[c] = "ticker"
        elif "security" in cl:
            rename[c] = "name"
        elif "gics sector" in cl:
            rename[c] = "sector"
        elif "gics sub" in cl or "sub-industry" in cl:
            rename[c] = "industry"
    df = df.rename(columns=rename)
    df = df[["ticker", "name", "sector", "industry"]].copy()

    # yfinance uses '-' instead of '.' for class shares (BRK.B -> BRK-B)
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    return df


def top_n_by_liquidity(
    universe: pd.DataFrame,
    n: int = 200,
    prices: pd.DataFrame | None = None,
    volumes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    If you've already loaded price/volume data, rank by 60-day median
    dollar volume and keep the top N. Otherwise return universe unchanged.
    """
    if prices is None or volumes is None:
        return universe.head(n).reset_index(drop=True)

    dv = (prices * volumes).tail(60).median()
    keep = dv.sort_values(ascending=False).head(n).index.tolist()
    return universe[universe["ticker"].isin(keep)].reset_index(drop=True)
