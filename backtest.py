"""
Portfolio engine.

Takes per-name positions (in {-1, 0, +1}) and returns, applies:
  - cross-sectional dollar neutralization (sum of weights == 0)
  - per-name caps
  - sector caps
  - vol targeting at the portfolio level
  - transaction costs and borrow

Outputs a daily PnL series and the realized portfolio weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import CostConfig, apply_costs


@dataclass
class PortfolioConfig:
    target_vol: float = 0.10        # annualized
    vol_lookback: int = 21          # days for realized vol estimate
    per_name_cap: float = 0.02      # max 2% of NAV per name
    sector_gross_cap: float = 0.25  # max 25% gross per sector
    max_gross: float = 2.0          # cap total gross at 200% of NAV
    vol_floor: float = 0.04         # don't lever up insanely in calm regimes
    vol_ceiling: float = 0.40       # don't size down to nothing in panics


def _normalize_dollar_neutral(
    raw: pd.Series, sectors: pd.Series, cfg: PortfolioConfig,
) -> pd.Series:
    """
    Convert a row of raw {-1, 0, +1} signals into dollar-neutral weights.
    Apply per-name and per-sector caps.
    """
    if raw.abs().sum() == 0:
        return raw * 0.0

    # rescale so longs sum to +0.5 and shorts sum to -0.5 (gross 1.0)
    longs = raw[raw > 0]
    shorts = raw[raw < 0]
    w = raw.astype(float) * 0
    if len(longs) > 0:
        w[longs.index] = 0.5 / len(longs)
    if len(shorts) > 0:
        w[shorts.index] = -0.5 / len(shorts)

    # per-name cap
    w = w.clip(lower=-cfg.per_name_cap, upper=cfg.per_name_cap)

    # sector cap (on gross)
    if sectors is not None:
        df = pd.DataFrame({"w": w, "sec": sectors.reindex(w.index)})
        for sec, grp in df.groupby("sec"):
            gross = grp["w"].abs().sum()
            if gross > cfg.sector_gross_cap and gross > 0:
                scale = cfg.sector_gross_cap / gross
                w.loc[grp.index] *= scale

    # re-neutralize after caps (mean-zero)
    if w.abs().sum() > 0:
        w = w - w.mean()
    return w


def build_portfolio(
    raw_positions: pd.DataFrame,
    returns: pd.DataFrame,
    sectors: pd.Series | None,
    pcfg: PortfolioConfig,
    ccfg: CostConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Run the portfolio. raw_positions is dates × names in {-1, 0, +1}.

    Returns
    -------
    pnl : daily portfolio return series (after costs)
    weights : dates × names realized weight matrix (in NAV fractions)
    """
    weights = pd.DataFrame(0.0, index=raw_positions.index,
                           columns=raw_positions.columns)

    for t in raw_positions.index:
        weights.loc[t] = _normalize_dollar_neutral(
            raw_positions.loc[t], sectors, pcfg)

    # cap gross
    gross = weights.abs().sum(axis=1)
    over = gross > pcfg.max_gross
    if over.any():
        scale = (pcfg.max_gross / gross).where(over, 1.0)
        weights = weights.mul(scale, axis=0)

    # gross-PnL pass (no costs) to estimate portfolio vol for sizing
    gross_pnl = (weights.shift(1).fillna(0) * returns.fillna(0)).sum(axis=1)

    # vol targeting: scale future weights by target/realized
    realized = gross_pnl.rolling(pcfg.vol_lookback).std() * np.sqrt(252)
    realized = realized.clip(lower=pcfg.vol_floor, upper=pcfg.vol_ceiling)
    scale = (pcfg.target_vol / realized).shift(1).fillna(1.0)
    weights = weights.mul(scale, axis=0)

    # apply costs after sizing
    net_pnl_per_name = apply_costs(weights, returns, ccfg)
    pnl = net_pnl_per_name.sum(axis=1)
    pnl.name = "pnl"
    return pnl, weights
