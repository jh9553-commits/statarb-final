"""
End-to-end driver for the statarb project.

Runs and compares three methods on a common universe and date range:

  Method 1 (M1)  Short-term reversal baseline. Cross-sectional ranking of
                 past 5-day returns. Long bottom quintile, short top.
  Method 2 (M2)  PCA residual stat arb (Avellaneda-Lee). Same trade
                 mechanism but signal comes from OU s-scores fit to
                 PCA-residual cumulative returns.
  Method 3 (M3)  Cointegration pairs (Engle-Granger ADF + OU half-life
                 filter, z-score state machine).

Same portfolio engine for all three (vol target, sector caps, costs).

Outputs land in results/:
  summary.csv               Sharpe / DD / turnover / hit rate table
  equity_curves.png         All three methods + SPY
  drawdowns.png             Drawdown overlay
  rolling_sharpe.png        Method 1 and 2, rolling 6m Sharpe
  regime_decomposition.csv  Per-method, per-VIX-regime stats
  regime_sharpe.png         Bar chart
  annual_returns.csv        Per-method, per-year stats
  pnl_M1.csv / M2 / M3      Daily PnL series
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.universe import fetch_sp500
from src.data import load_prices, compute_returns, load_benchmark
from src.pairs import find_pairs, pair_signals
from src.pca_residual import (
    StatArbConfig,
    compute_sscores,
    xsection_positions,
    short_term_reversal_signal,
)
from src.backtest import PortfolioConfig, build_portfolio
from src.costs import CostConfig
from src.analysis import (
    summary,
    annual_decomposition,
    regime_decomposition,
    vix_regime,
)
from src.plots import equity_curve, drawdown_curve, rolling_sharpe, regime_bars

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger(__name__)


def _banner(msg: str) -> None:
    LOG.info("=" * 64)
    LOG.info(msg)
    LOG.info("=" * 64)


def run_method1(returns, sec_series, pcfg, ccfg):
    """Cross-sectional short-term reversal baseline."""
    raw = short_term_reversal_signal(returns, lookback=5, quantile=0.2)
    pnl, w = build_portfolio(raw, returns, sec_series, pcfg, ccfg)
    return pnl, w


def run_method2(returns, sec_series, pcfg, ccfg):
    """PCA residual stat arb (Avellaneda-Lee)."""
    cfg = StatArbConfig(
        pca_window=252,
        n_components=5,
        ar_window=120,
        refit_every=21,
    )
    s_scores, kappas = compute_sscores(returns, cfg)
    raw = xsection_positions(s_scores, kappas, cfg, quantile=0.2)
    pnl, w = build_portfolio(raw, returns, sec_series, pcfg, ccfg)
    return pnl, w


def run_method3(prices, log_prices, returns, sectors, sec_series, pcfg, ccfg):
    """Cointegration pairs. Rebalanced quarterly."""
    rebal = pd.date_range(
        start=prices.index[252], end=prices.index[-1], freq="QE"
    )
    active_pairs: list = []
    for r_date in rebal:
        idx = prices.index.get_indexer([r_date], method="ffill")[0]
        if idx < 252:
            continue
        window = log_prices.iloc[idx - 252 : idx]
        new_pairs = find_pairs(window, sectors)
        if new_pairs:
            active_pairs = new_pairs[:80]
            LOG.info(f"  {r_date.date()}: selected {len(active_pairs)} pairs")
    if not active_pairs:
        active_pairs = find_pairs(log_prices.tail(252), sectors)

    pos_a, pos_b = pair_signals(active_pairs, log_prices)
    pair_pos_names = pd.DataFrame(
        0.0, index=pos_a.index, columns=prices.columns
    )
    for p in active_pairs:
        col = f"{p.a}|{p.b}"
        if p.a in pair_pos_names.columns:
            pair_pos_names[p.a] = pair_pos_names[p.a] + pos_a[col]
        if p.b in pair_pos_names.columns:
            pair_pos_names[p.b] = pair_pos_names[p.b] + pos_b[col]
    raw = np.sign(pair_pos_names)
    pnl, w = build_portfolio(raw, returns, sec_series, pcfg, ccfg)
    return pnl, w, active_pairs


def main(start: str, end: str, n_names: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Universe + prices
    # ------------------------------------------------------------------
    _banner(f"UNIVERSE: top {n_names} S&P 500 names by 60d median $vol")
    universe = fetch_sp500(ROOT / "data" / "sp500.csv")
    initial = universe["ticker"].tolist()[: min(350, len(universe))]
    LOG.info(f"Loading prices ({len(initial)} tickers, {start} → {end})")
    prices, volumes = load_prices(
        initial, start=start, end=end, cache_dir=ROOT / "data" / "cache"
    )
    dv = (prices * volumes).tail(60).median().sort_values(ascending=False)
    keep = dv.head(n_names).index.tolist()
    prices = prices[keep]
    volumes = volumes[keep]
    universe = universe[universe["ticker"].isin(keep)].reset_index(drop=True)
    sectors = dict(zip(universe["ticker"], universe["sector"]))
    sec_series = pd.Series(sectors)
    LOG.info(f"Final universe: {len(keep)} names, {prices.shape[0]} days")

    returns = compute_returns(prices)
    log_prices = np.log(prices)

    spy = load_benchmark(
        "SPY", start=start, end=end, cache_dir=ROOT / "data" / "cache"
    )
    spy_ret = spy.pct_change()
    try:
        vix = load_benchmark(
            "^VIX", start=start, end=end, cache_dir=ROOT / "data" / "cache"
        )
    except Exception as e:
        LOG.warning(f"VIX fetch failed: {e}; using rolling SPY vol instead")
        vix = spy_ret.rolling(21).std() * np.sqrt(252) * 100

    pcfg = PortfolioConfig()
    ccfg = CostConfig()

    # ------------------------------------------------------------------
    # 2. Method 1: short-term reversal
    # ------------------------------------------------------------------
    _banner("METHOD 1: short-term reversal baseline (5d cross-sectional)")
    pnl_m1, w_m1 = run_method1(returns, sec_series, pcfg, ccfg)
    s_m1 = summary(pnl_m1, w_m1)
    LOG.info(f"M1: {s_m1}")

    # ------------------------------------------------------------------
    # 3. Method 2: PCA residual stat arb
    # ------------------------------------------------------------------
    _banner("METHOD 2: PCA residual stat arb (Avellaneda-Lee)")
    pnl_m2, w_m2 = run_method2(returns, sec_series, pcfg, ccfg)
    s_m2 = summary(pnl_m2, w_m2)
    LOG.info(f"M2: {s_m2}")

    # ------------------------------------------------------------------
    # 4. Method 3: cointegration pairs
    # ------------------------------------------------------------------
    _banner("METHOD 3: cointegration pairs")
    pnl_m3, w_m3, pairs_used = run_method3(
        prices, log_prices, returns, sectors, sec_series, pcfg, ccfg
    )
    s_m3 = summary(pnl_m3, w_m3)
    LOG.info(f"M3: {s_m3}")
    LOG.info(f"Final-window pair count: {len(pairs_used)}")

    # ------------------------------------------------------------------
    # 5. Benchmark
    # ------------------------------------------------------------------
    spy_aligned = spy_ret.reindex(pnl_m1.index).fillna(0)
    s_spy = summary(spy_aligned)

    # ------------------------------------------------------------------
    # 6. Summary table
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(
        {
            "M1_short_reversal": s_m1,
            "M2_PCA_residual": s_m2,
            "M3_cointegration_pairs": s_m3,
            "SPY_benchmark": s_spy,
        }
    ).T
    summary_df.to_csv(out_dir / "summary.csv")
    LOG.info("\n=== SUMMARY ===\n" + summary_df.round(4).to_string())

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    pnls = {
        "M1: short-term reversal": pnl_m1,
        "M2: PCA residual": pnl_m2,
        "M3: cointegration pairs": pnl_m3,
        "SPY": spy_aligned,
    }
    equity_curve(
        pnls,
        title="Strategy equity curves (vol-targeted 10%, net of 10 bps RT)",
        save_to=out_dir / "equity_curves.png",
    )
    drawdown_curve(pnls, save_to=out_dir / "drawdowns.png")

    # rolling sharpe for M1 and M2 only
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, p in [("M1", pnl_m1), ("M2", pnl_m2)]:
        rs = p.rolling(126).mean() / p.rolling(126).std() * np.sqrt(252)
        ax.plot(rs.index, rs.values, label=name, linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_title("Rolling 6-month Sharpe")
    ax.set_ylabel("Annualized Sharpe")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "rolling_sharpe.png", dpi=120, bbox_inches="tight")

    # ------------------------------------------------------------------
    # 8. Annual decomposition
    # ------------------------------------------------------------------
    ann_frames = []
    for name, p in [("M1", pnl_m1), ("M2", pnl_m2), ("M3", pnl_m3)]:
        a = annual_decomposition(p)
        a["method"] = name
        ann_frames.append(a)
    annual = pd.concat(ann_frames, ignore_index=True)
    annual.to_csv(out_dir / "annual_returns.csv", index=False)
    LOG.info("\n=== ANNUAL ===\n" + annual.round(3).to_string())

    # ------------------------------------------------------------------
    # 9. VIX regime decomposition
    # ------------------------------------------------------------------
    vix_aligned = vix.reindex(pnl_m1.index).ffill()
    regime = vix_regime(vix_aligned)
    regime_frames = []
    for name, p in [("M1", pnl_m1), ("M2", pnl_m2), ("M3", pnl_m3)]:
        r = regime_decomposition(
            p, regime, labels=["low_vol", "mid_vol", "high_vol"]
        )
        r["method"] = name
        regime_frames.append(r)
    regime_all = pd.concat(regime_frames, ignore_index=True)
    regime_all.to_csv(out_dir / "regime_decomposition.csv", index=False)
    LOG.info("\n=== REGIME ===\n" + regime_all.round(3).to_string())

    # Grouped bar chart of Sharpe by regime
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    regs = ["low_vol", "mid_vol", "high_vol"]
    x = np.arange(len(regs))
    for i, name in enumerate(["M1", "M2", "M3"]):
        rows = regime_all[regime_all["method"] == name].set_index("regime")
        vals = [rows.loc[r, "sharpe"] if r in rows.index else 0 for r in regs]
        ax.bar(x + (i - 1) * width, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(regs)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Sharpe")
    ax.set_title("Sharpe by VIX regime (terciles)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "regime_sharpe.png", dpi=120, bbox_inches="tight")

    # ------------------------------------------------------------------
    # 10. Save daily PnLs
    # ------------------------------------------------------------------
    pnl_m1.to_csv(out_dir / "pnl_M1.csv")
    pnl_m2.to_csv(out_dir / "pnl_M2.csv")
    pnl_m3.to_csv(out_dir / "pnl_M3.csv")

    LOG.info(f"\n✓ All outputs written to {out_dir.resolve()}")
    return summary_df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2025-01-01")
    p.add_argument("--n_names", type=int, default=200)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    main(args.start, args.end, args.n_names, out_dir=Path(args.out))
