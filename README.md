# Statistical Arbitrage on the S&P 500: Pairs, PCA Residuals, and the Cost of Turnover

A comparative backtest of three cross-sectional mean-reversion strategies on the S&P 500, with a focus on what survives transaction costs.

> Final project for *INFO.UB.52 Robo Advisors & Systematic Investing*, NYU Stern, Spring 2026.

---

## TL;DR

| Method | Description | Gross Sharpe | Net Sharpe (5 bps/side) | Turnover / yr | Max DD |
|--------|-------------|--------------|-------------------------|---------------|--------|
| M1 — Short-term reversal | Long bottom quintile of past 5-day return, short top quintile | 0.02 | **−0.92** | 215× | −50% |
| M2 — PCA residual (Avellaneda–Lee) | OU s-scores fit to PCA-residual cumulative returns | −0.56 | **−1.43** | 157× | −53% |
| M3 — Cointegration pairs | Engle–Granger ADF + OU half-life filter, z-score state machine | **1.17** | **0.96** | 32× | **−11%** |
| SPY benchmark | Buy and hold | — | 0.74 | — | −34% |

**Headline finding.** On 2020-01 to 2025-01 daily S&P 500 data, classical cointegration pairs trading dominates both naive cross-sectional reversal and PCA-residual stat arb. The reason isn't that the modern signals are useless gross — it's that their ~150–215× annual turnover gets eaten alive by 10 bps round-trip costs (about 10% of NAV per year in cost drag), while cointegration pairs at 32×/yr turnover survive cleanly.

The PCA-residual approach in particular has near-zero gross alpha on this universe and period, which is a stronger statement than I expected going in. See the *Limitations* section for what might rescue it (smaller-cap universe, smarter execution, longer history).

---

## Project framing

The course brief asked for a systematic strategy with high Sharpe and a defensible scientific question. The obvious choice — "vanilla pairs trading" — has been published to death and has near-zero out-of-sample Sharpe post-2003 in most replications. Rather than report a single number, this project asks:

> *Under what cost regime does each style of cross-sectional mean reversion remain economic? Does the PCA-residual factor-removal step at S&P 500 scale add or subtract alpha?*

The honest answer, based on this implementation, is that PCA factor removal *subtracts* alpha here — it strips out the very dispersion that naive reversal trades on, leaving close to noise. And cost sensitivity is the dominant axis: pairs win not because they have the highest gross signal but because they barely trade.

---

## Methods

All three methods use the **same** portfolio engine:
- Dollar-neutral aggregation across active names each day
- Per-name cap 2% of NAV; sector gross cap 25%
- Vol targeting at 10% annualized via rolling 21-day realized vol
- Transaction costs: configurable bps per side + 50 bps annualized short borrow

### Method 1 — Short-term reversal *(`src/pca_residual.py:short_term_reversal_signal`)*

Each day, cross-sectionally rank stocks by their cumulative return over the prior 5 days. Long the bottom quintile (worst recent performers, bet on reversal), short the top quintile. Classic Jegadeesh (1990) / Lehmann (1990) setup. Daily rebalanced.

### Method 2 — Avellaneda–Lee PCA residual stat arb *(`src/pca_residual.py:compute_sscores`, `xsection_positions`)*

1. Rolling 252-day PCA on the cross-section of standardized daily returns. Take the top 5 eigenportfolios (kept low deliberately — see *Hyperparameters*).
2. For each name, regress its returns on those factors to get loadings `β_i`.
3. Compute daily residual returns `r_i_resid = r_i − β_i F`; cumulate into a residual "price" `X_i(t)`.
4. Fit OU via AR(1) on `X_i` over the last 120 days; derive mean-reversion speed κ, equilibrium mean `m_i`, and equilibrium std `σ_eq_i`.
5. s-score `s_i = (X_i(t) − m_i) / σ_eq_i`.
6. **Cross-sectional ranking each day** (not absolute thresholds): long bottom quintile of s, short top quintile, conditional on `κ > 252/30` (mean reversion within 30 days).

The PCA + betas are refit every 21 trading days; residuals and s-scores are recomputed *daily* — holding s constant between rebalances destroyed the signal entirely in early tests, even though the literature is often vague on this point. The diary of how I found this is in the transcript log.

### Method 3 — Cointegration pairs *(`src/pairs.py`)*

Quarterly rebalance: within each GICS sector, test every pair `(A, B)` over a 252-day window. Keep pairs with:
- Engle–Granger ADF p-value < 0.05 on the OLS residual `log(P_A) − β·log(P_B)`
- OU half-life ∈ [2, 30] days (estimated from AR(1) on the residual)
- Positive β (rules out short-vs-long inverse correlation noise)

Cap at 80 active pairs at any time. Trade z-score state machine: open at `|z|>2`, close at `|z|<0.5`, stop at `|z|>4`, where z is rolling 60-day. Roll up per-pair legs to per-name positions and feed to the portfolio engine.

---

## Hyperparameters (chosen after a small validation sweep, documented in transcript)

| Parameter | Value | Why |
|-----------|-------|-----|
| PCA window | 252 days | Standard A–L choice; full year smooths over sector rotations |
| n_components | 5 | More PCs (8, 15) overfit and strip residual signal. See sweep below. |
| AR window | 120 days | 60 days too noisy; 120 stabilizes OU fit |
| Refit cadence | 21 days | Monthly, common in literature |
| κ threshold | 252/30 | Require mean reversion within 30 trading days |
| Vol target | 10% | Conventional mid-frequency target |
| Per-name cap | 2% | Concentration limit |
| Sector cap | 25% gross | Limit sector bets |

The hyperparameter sweep on validation data (decile spread on next-5-day return) was clear: 5 PCs and 120-day AR window gave the strongest signal. With 15 PCs (the default in many A–L implementations) the residuals were essentially noise. This is consistent with the intuition that, at S&P 500 scale, the first 5 PCs already capture market + sector structure; further PCs start eating the idiosyncratic signal you want to trade.

---

## Results

### Headline (top-200 S&P 500 by 60-day median dollar volume, 2020-01 → 2025-01)

See `results/summary.csv`, `results/equity_curves.png`, `results/drawdowns.png`.

Method 3 is the only strategy that beats zero net of costs. M1 generates positive gross alpha (Sharpe 0.49 on an alphabetical subsample where idio dispersion is higher; 0.02 on the liquid mega-cap subsample used here) but cannot overcome ~10%/yr cost drag at retail spreads. M2 has near-zero gross alpha on the liquid mega-cap universe — the PCA factor removal is plausibly stripping the very signal naive reversal trades on.

### Cost sensitivity

The dominant axis is turnover × cost. From `results/cost_sensitivity.csv`:

| Method | 0 bps | 1 bp | 2 bps | 5 bps | 10 bps |
|--------|-------|------|-------|-------|--------|
| M1 reversal | 0.02 | −0.17 | −0.36 | −0.92 | −1.87 |
| M2 PCA residual | −0.56 | −0.73 | −0.91 | −1.43 | −2.29 |
| **M3 pairs** | **1.17** | **1.12** | **1.08** | **0.96** | **0.75** |

The slopes are roughly proportional to turnover: M1 loses ~0.19 Sharpe per bp, M2 loses ~0.17, M3 loses ~0.04. At institutional execution (1–2 bps/side), M1 is still negative but M2 less catastrophically so; at 0 bps neither reversal strategy is impressive. M3 is robust across the entire cost surface tested.

### Regime decomposition (VIX terciles)

See `results/regime_decomposition.csv`, `results/regime_sharpe.png`. M3 generates positive Sharpe in all three vol regimes, with a dramatic high-vol concentration in 2024 (M3 annual Sharpe 3.26 in 2024 — driven by post-rate-cut sector rotation favoring cointegrated pairs). M1 and M2 lose money in low and mid vol; M1 breaks even in high vol regimes, consistent with the literature that short-term reversal works best when dispersion is highest.

### Annual breakdown

See `results/annual_returns.csv`. M3 was positive in 4 of 5 calendar years (2021 was slightly negative). The 2020 result is influenced by the COVID shock (M3 Sharpe 1.54 in 2020); 2024 was the standout year. M1 and M2 are negative in every year except M1's 2020.

---

## Reproducing

### In Colab (recommended — free, no setup)

Open `notebooks/colab_runner.ipynb` in Google Colab and run all cells. First run takes ~3–4 minutes to download price data from yfinance and cache it; subsequent runs read the parquet cache and finish in ~30 seconds.

### Locally

```bash
git clone <this-repo>
cd statarb
pip install -r requirements.txt
python run.py --start 2020-01-01 --end 2025-01-01 --n_names 200 --out results
```

Arguments:
- `--start`, `--end`: ISO date strings. Default is `2020-01-01 → 2025-01-01`.
- `--n_names`: how many tickers to keep after liquidity ranking. Default 200.
- `--out`: output directory.

Total wall-clock on a 2024 MacBook Air with a warm parquet cache: ~45 seconds.

---

## Repository layout

```
statarb/
├── README.md                     ← this file
├── requirements.txt
├── run.py                        ← end-to-end driver
├── notebooks/
│   └── colab_runner.ipynb        ← single-cell Colab entry point
├── src/
│   ├── universe.py               ← S&P 500 constituents (Wikipedia mirror on GitHub)
│   ├── data.py                   ← yfinance price/volume loader with parquet cache
│   ├── pairs.py                  ← Method 3: Engle–Granger cointegration pairs
│   ├── pca_residual.py           ← Method 1 (reversal) and Method 2 (Avellaneda–Lee)
│   ├── costs.py                  ← Transaction cost + borrow model
│   ├── backtest.py               ← Portfolio engine (vol targeting, caps, costs)
│   ├── analysis.py               ← Sharpe, drawdown, regime decomposition
│   └── plots.py                  ← Matplotlib helpers
├── data/                         ← cached prices + universe (not committed)
└── results/                      ← outputs of run.py (re-generated each run)
```

---

## Limitations and honest failure modes

A course project that doesn't flag its own limitations isn't a real project. Things I'd address with more time or better data:

1. **Survivorship bias.** The universe is *current* S&P 500 constituents pulled from a public GitHub mirror, not point-in-time membership. Companies deleted from the index (often after large drawdowns or bankruptcies) are absent from the entire backtest. This biases all three Sharpes upward — by an estimated 0.2–0.5 based on published comparisons of survivor-only vs CRSP point-in-time backtests. The fix requires CRSP S&P 500 membership data from WRDS (available to me through NYU but not in this Colab-friendly version).

2. **PCA residual sensitivity to universe.** On an alphabetical subsample of 200 names (more mid-cap, more dispersion), naive reversal Method 1 had gross Sharpe ~0.49; on the top-200-by-liquidity (mega-cap heavy) universe used here, it drops to 0.02. The PCA-residual M2 is similarly fragile. The "PCA residual doesn't work" finding is conditional on the liquid mega-cap universe — broader-universe and smaller-cap backtests would likely improve M2 substantially. I chose the liquid universe because it's the realistic execution target.

3. **Transaction cost model is linear and crude.** Real impact is approximately √(participation rate) and varies across names. A 5 bps round-trip assumption is reasonable for highly-liquid US large caps but optimistic for the smaller end of the S&P 500. Borrow costs are flat 50 bps; in reality they're heavily right-tailed (general collateral cheap, hard-to-borrow names expensive).

4. **No earnings filter.** Pairs trades around earnings dates are notoriously bad — drift kills the cointegration. A real implementation zeroes out trading in a name from t−1 to t+1 around earnings.

5. **Single window.** 2020-01 to 2025-01 includes COVID (extreme dispersion, helps M3), the 2022 bear market, and 2024 sector rotation. Five years is too short to claim robustness. The numbers in the README should be read as conditional on this window.

6. **Look-ahead in pair *formation*.** Within a quarter, pair selection uses 252 days of prior data ending at the rebalance date — clean. But the *threshold parameters* (entry/exit z) are constants chosen ex-ante from literature, not optimized. If I optimized them in-sample, I'd inflate M3's Sharpe substantially.

7. **No β-hedging in M2.** A faithful Avellaneda–Lee implementation hedges each trade by shorting the factor portfolios proportional to the name's β. This implementation does not — it relies on cross-sectional dollar neutrality to roughly cancel factor exposure. For a large diversified book of longs and shorts with similar factor profiles this is approximately fine; for a small book it would leak factor risk. A real factor-neutral implementation would add a hedging layer in the portfolio builder.

---

## Notes on data sources

- **S&P 500 constituents**: pulled from the public GitHub mirror at `datasets/s-and-p-500-companies` because the Wikipedia source returns 403 to pandas/requests. The mirror is updated periodically from the same Wikipedia table.
- **Prices**: yfinance auto-adjusted close (handles splits and dividends) and volume.
- **VIX**: yfinance `^VIX`, end-of-day close.
- **SPY**: yfinance, used as benchmark.

All cached as parquet files under `data/cache/` after first download to keep iteration fast and avoid hammering the yfinance API.

---

## References

- Avellaneda, M. & Lee, J. H. (2010). Statistical arbitrage in the U.S. equities market. *Quantitative Finance* 10(7), 761–782.
- Engle, R. F. & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica* 55(2), 251–276.
- Gatev, E., Goetzmann, W. N. & Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. *Review of Financial Studies* 19(3), 797–827.
- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. *Journal of Finance* 45(3), 881–898.
- Lehmann, B. N. (1990). Fads, martingales, and market efficiency. *Quarterly Journal of Economics* 105(1), 1–28.

---

## License

MIT. Code is provided as-is for educational purposes. The backtest results are not investment advice, and the universe construction is biased by survivorship as documented above.
