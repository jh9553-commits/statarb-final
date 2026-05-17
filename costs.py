"""
Transaction cost model.

Costs in a daily-rebalanced stat arb portfolio are dominated by:
  - Commissions / fees: trivially small on US equities post-2019 (~0)
  - Bid-ask spread: ~1-3 bps each way for S&P 500 names
  - Market impact: roughly sqrt(participation) but we use a linear
    approximation here as a first cut
  - Borrow cost on the short leg: ~50-200 bps annualized for general
    collateral; we apply a flat per-name annual borrow on shorts

For a course project these defaults are reasonable; for a fund-level
model you'd calibrate impact per-name from execution data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostConfig:
    bps_per_side: float = 5.0       # round-trip ~10 bps
    borrow_bps_annual: float = 50.0 # short borrow
    # If you want to add an impact term proportional to size:
    # impact_per_million: float = 1.0  (bps per $1M traded)


def apply_costs(
    positions: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: CostConfig,
) -> pd.DataFrame:
    """
    Subtract transaction costs and short borrow from per-name PnL.

    Inputs are in units where positions are dollar exposure as a
    fraction of total portfolio NAV (e.g. +0.01 means long 1% of NAV).
    """
    # turnover-based costs: |Δposition| * (bps / 1e4)
    turnover = positions.diff().abs().fillna(positions.abs().iloc[0])
    cost_t = turnover * (cfg.bps_per_side / 1e4)

    # borrow: charged on the absolute value of *short* positions, per day
    short_dollars = (-positions).clip(lower=0)
    daily_borrow = cfg.borrow_bps_annual / 1e4 / 252.0
    borrow_t = short_dollars * daily_borrow

    gross_pnl = positions.shift(1).fillna(0) * returns.fillna(0)
    net_pnl = gross_pnl - cost_t - borrow_t
    return net_pnl
