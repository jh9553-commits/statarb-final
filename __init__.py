"""
statarb — Cross-sectional statistical arbitrage research code.

Modules:
  universe       S&P 500 constituent fetching (Wikipedia)
  data           Price/volume loading from yfinance with caching
  pairs          Method A: cointegration-based pairs trading
  pca_residual   Method B: Avellaneda-Lee PCA residual stat arb
  costs          Transaction cost model
  backtest       Portfolio construction (vol targeting, caps, costs)
  analysis       Performance metrics and regime decomposition
  plots          Matplotlib plotting helpers
"""
