"""
Price/volume data loading from yfinance with on-disk caching.

We pull daily adjusted OHLCV. Adjusted close handles splits and dividends,
which is what we want for returns.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf

LOG = logging.getLogger(__name__)


def load_prices(
    tickers: Iterable[str],
    start: str,
    end: str,
    cache_dir: str | Path | None = None,
    batch_size: int = 50,
    pause: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download adjusted closes and volumes for the given tickers.

    Returns
    -------
    prices : DataFrame indexed by date, columns are tickers (adjusted close)
    volumes : DataFrame indexed by date, columns are tickers (share volume)
    """
    tickers = list(tickers)
    cache_file = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = f"prices_{start}_{end}_{len(tickers)}.parquet"
        cache_file = cache_dir / key
        if cache_file.exists():
            LOG.info(f"Loading prices from cache: {cache_file}")
            data = pd.read_parquet(cache_file)
            prices = data.xs("close", axis=1, level=1)
            volumes = data.xs("volume", axis=1, level=1)
            return prices, volumes

    LOG.info(f"Downloading {len(tickers)} tickers from yfinance "
             f"({start} to {end})")

    all_close = []
    all_vol = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        LOG.info(f"  batch {i // batch_size + 1}: {batch[0]}..{batch[-1]}")
        df = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=True,    # split/div-adjusted prices in 'Close'
            progress=False,
            group_by="ticker",
            threads=True,
        )
        # yf returns different shapes for one vs many tickers
        if isinstance(df.columns, pd.MultiIndex):
            close = pd.DataFrame({t: df[t]["Close"] for t in batch
                                  if t in df.columns.get_level_values(0)})
            vol = pd.DataFrame({t: df[t]["Volume"] for t in batch
                                if t in df.columns.get_level_values(0)})
        else:
            close = df[["Close"]].rename(columns={"Close": batch[0]})
            vol = df[["Volume"]].rename(columns={"Volume": batch[0]})
        all_close.append(close)
        all_vol.append(vol)
        time.sleep(pause)

    prices = pd.concat(all_close, axis=1).sort_index()
    volumes = pd.concat(all_vol, axis=1).sort_index()

    # drop tickers with too much missing data (delisted / illiquid)
    valid_frac = prices.notna().mean()
    keep = valid_frac[valid_frac > 0.9].index
    dropped = set(prices.columns) - set(keep)
    if dropped:
        LOG.info(f"Dropping {len(dropped)} tickers with >10% missing")
    prices = prices[keep]
    volumes = volumes[keep]

    # forward-fill small gaps (up to 3 days)
    prices = prices.ffill(limit=3)
    volumes = volumes.fillna(0)

    if cache_file is not None:
        out = pd.concat({"close": prices, "volume": volumes}, axis=1)
        out.columns = out.columns.swaplevel(0, 1)
        out = out.sort_index(axis=1)
        out.to_parquet(cache_file)
        LOG.info(f"Cached to {cache_file}")

    return prices, volumes


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns. We use simple (not log) returns throughout
    because we aggregate across names in a portfolio, which is the
    arithmetic-return setting."""
    return prices.pct_change().replace([np.inf, -np.inf], np.nan)


def load_benchmark(
    symbol: str, start: str, end: str, cache_dir: str | Path | None = None
) -> pd.Series:
    """Load a benchmark series (e.g. SPY, VIX)."""
    cache_file = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{symbol}_{start}_{end}.parquet"
        if cache_file.exists():
            return pd.read_parquet(cache_file).iloc[:, 0]

    df = yf.download(symbol, start=start, end=end, auto_adjust=True,
                     progress=False)
    s = df["Close"].squeeze()
    s.name = symbol
    if cache_file is not None:
        s.to_frame().to_parquet(cache_file)
    return s
