"""
Performance analytics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe(pnl: pd.Series, periods_per_year: int = 252) -> float:
    pnl = pnl.dropna()
    if pnl.std() == 0 or len(pnl) < 30:
        return float("nan")
    return float(pnl.mean() / pnl.std() * np.sqrt(periods_per_year))


def max_drawdown(pnl: pd.Series) -> float:
    eq = (1 + pnl.fillna(0)).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min())


def calmar(pnl: pd.Series) -> float:
    mdd = abs(max_drawdown(pnl))
    if mdd < 1e-9:
        return float("nan")
    ann_ret = (1 + pnl.fillna(0)).prod() ** (252 / len(pnl)) - 1
    return float(ann_ret / mdd)


def hit_rate(pnl: pd.Series) -> float:
    p = pnl.dropna()
    if len(p) == 0:
        return float("nan")
    return float((p > 0).mean())


def turnover(weights: pd.DataFrame) -> float:
    """Annualized one-way turnover as fraction of gross NAV."""
    turn = weights.diff().abs().sum(axis=1)
    return float(turn.mean() * 252)


def summary(pnl: pd.Series, weights: pd.DataFrame | None = None) -> dict:
    p = pnl.dropna()
    out = {
        "ann_return": float((1 + p).prod() ** (252 / max(len(p), 1)) - 1),
        "ann_vol": float(p.std() * np.sqrt(252)),
        "sharpe": sharpe(p),
        "max_drawdown": max_drawdown(p),
        "calmar": calmar(p),
        "hit_rate": hit_rate(p),
        "n_days": int(len(p)),
    }
    if weights is not None:
        out["turnover_ann"] = turnover(weights)
        out["avg_gross"] = float(weights.abs().sum(axis=1).mean())
        out["avg_names"] = float((weights != 0).sum(axis=1).mean())
    return out


def regime_decomposition(
    pnl: pd.Series, regime: pd.Series, labels: list[str] | None = None,
) -> pd.DataFrame:
    """
    Bucket pnl by the regime label series and compute summary per bucket.
    `regime` should be a categorical series aligned to pnl's index.
    """
    df = pd.DataFrame({"pnl": pnl, "regime": regime}).dropna()
    rows = []
    cats = labels or sorted(df["regime"].unique())
    for c in cats:
        sub = df[df["regime"] == c]["pnl"]
        rows.append({
            "regime": c,
            "n_days": len(sub),
            "sharpe": sharpe(sub),
            "ann_ret": (1 + sub).prod() ** (252 / max(len(sub), 1)) - 1,
            "ann_vol": sub.std() * np.sqrt(252),
            "hit_rate": hit_rate(sub),
        })
    return pd.DataFrame(rows)


def vix_regime(vix: pd.Series, quantiles=(1 / 3, 2 / 3)) -> pd.Series:
    """Categorize each date as 'low', 'mid', 'high' VIX regime."""
    q1, q2 = vix.quantile(quantiles[0]), vix.quantile(quantiles[1])
    out = pd.Series(index=vix.index, dtype=object)
    out[vix <= q1] = "low_vol"
    out[(vix > q1) & (vix <= q2)] = "mid_vol"
    out[vix > q2] = "high_vol"
    return out


def annual_decomposition(pnl: pd.Series) -> pd.DataFrame:
    """Per-year Sharpe and returns."""
    df = pnl.to_frame("pnl")
    df["year"] = df.index.year
    rows = []
    for y, sub in df.groupby("year"):
        rows.append({
            "year": int(y),
            "n_days": len(sub),
            "sharpe": sharpe(sub["pnl"]),
            "ann_ret": (1 + sub["pnl"]).prod() - 1,
            "max_dd": max_drawdown(sub["pnl"]),
        })
    return pd.DataFrame(rows)
