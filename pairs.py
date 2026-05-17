"""
Method A: cointegration-based pairs trading.

For each rebalance date:
  1. For each within-sector pair, regress log(P1) on log(P2) to get beta.
  2. ADF test on the residual; keep if p < threshold.
  3. Estimate Ornstein-Uhlenbeck half-life via AR(1) on the spread.
  4. Filter to pairs with reasonable half-lives (2-30 days).
Once a pair is "validated", run a z-score strategy:
  - Open long (spread) at z < -entry, close at z > -exit
  - Open short at z > entry, close at z < exit
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

LOG = logging.getLogger(__name__)


@dataclass
class Pair:
    a: str
    b: str
    beta: float
    half_life: float
    adf_p: float


def _ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    """OLS slope, no intercept handling here (we'll demean the spread)."""
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / (x @ x))


def _half_life(spread: np.ndarray) -> float:
    """Half life from AR(1) on differences: dS_t = a + b*S_{t-1} + e"""
    s = spread[~np.isnan(spread)]
    if len(s) < 30:
        return np.inf
    ds = np.diff(s)
    s_lag = s[:-1]
    s_lag = s_lag - s_lag.mean()
    b = (s_lag @ ds) / (s_lag @ s_lag)
    if b >= 0:  # not mean reverting
        return np.inf
    return -np.log(2) / b


def find_pairs(
    log_prices: pd.DataFrame,
    sectors: dict[str, str],
    adf_p_max: float = 0.05,
    hl_min: float = 2.0,
    hl_max: float = 30.0,
    lookback: int = 252,
) -> list[Pair]:
    """
    Scan all within-sector pairs over the last `lookback` days and keep
    those passing the cointegration + half-life filters.
    """
    window = log_prices.tail(lookback).dropna(axis=1, how="any")
    if window.shape[0] < lookback * 0.9:
        return []

    pairs: list[Pair] = []
    by_sector: dict[str, list[str]] = {}
    for t in window.columns:
        sec = sectors.get(t)
        if sec is None:
            continue
        by_sector.setdefault(sec, []).append(t)

    for sec, names in by_sector.items():
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                x = window[a].values
                y = window[b].values
                beta = _ols_beta(x, y)
                if beta <= 0:
                    continue
                spread = x - beta * y
                try:
                    adf_p = adfuller(spread, maxlag=1, autolag=None)[1]
                except Exception:
                    continue
                if adf_p > adf_p_max:
                    continue
                hl = _half_life(spread)
                if hl < hl_min or hl > hl_max:
                    continue
                pairs.append(Pair(a=a, b=b, beta=beta,
                                  half_life=hl, adf_p=adf_p))
    return pairs


def pair_signals(
    pairs: list[Pair],
    log_prices: pd.DataFrame,
    z_window: int = 60,
    entry: float = 2.0,
    exit: float = 0.5,
    stop: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each pair, produce position series for legs A and B.
    Returns two DataFrames (positions_a, positions_b) on (dates × pairs).
    Convention: when "long the spread" (z < -entry), buy A and short beta*B.
    Positions are in dollar units (unit gross before later scaling).
    """
    dates = log_prices.index
    cols = [f"{p.a}|{p.b}" for p in pairs]
    pos_a = pd.DataFrame(0.0, index=dates, columns=cols)
    pos_b = pd.DataFrame(0.0, index=dates, columns=cols)

    for p in pairs:
        if p.a not in log_prices.columns or p.b not in log_prices.columns:
            continue
        spread = log_prices[p.a] - p.beta * log_prices[p.b]
        mu = spread.rolling(z_window).mean()
        sd = spread.rolling(z_window).std()
        z = (spread - mu) / sd

        state = 0  # +1 long spread, -1 short spread, 0 flat
        col = f"{p.a}|{p.b}"
        for t, zt in z.items():
            if np.isnan(zt):
                continue
            if state == 0:
                if zt < -entry:
                    state = 1
                elif zt > entry:
                    state = -1
            elif state == 1:
                if zt > -exit or zt < -stop:
                    state = 0
            elif state == -1:
                if zt < exit or zt > stop:
                    state = 0
            # leg sizing: dollar-neutral. Long spread = +1 in A, -beta in B.
            pos_a.at[t, col] = state * 1.0
            pos_b.at[t, col] = -state * p.beta

    return pos_a, pos_b


def pair_returns(
    pos_a: pd.DataFrame, pos_b: pd.DataFrame,
    pairs: list[Pair], returns: pd.DataFrame,
) -> pd.DataFrame:
    """Convert pair positions into per-pair daily PnL fractions."""
    pnl = pd.DataFrame(0.0, index=pos_a.index, columns=pos_a.columns)
    for p in pairs:
        col = f"{p.a}|{p.b}"
        if p.a not in returns.columns or p.b not in returns.columns:
            continue
        # positions are at end of t-1, returns are over t
        r = (pos_a[col].shift(1) * returns[p.a]
             + pos_b[col].shift(1) * returns[p.b])
        pnl[col] = r.fillna(0)
    return pnl
