"""
Method B: PCA residual statistical arbitrage (Avellaneda & Lee, 2010).

Procedure:
  1. On a rebalance date, estimate factor structure via PCA on
     standardized returns over a `pca_window`-day window.
  2. For each name, regress its returns onto the top-K factor returns
     to obtain factor loadings (betas).
  3. Between rebalances, hold the eigenportfolio weights and per-name
     betas constant. Compute factor and residual returns daily.
  4. Each day, take the last `ar_window` residual returns, cumulate
     into a residual "price" X(t), fit AR(1), and compute s-score.
  5. Trade names with extreme s-scores, dollar-neutral.

Key design choice: the s-score is recomputed every day even though
PCA/betas are refit only every `refit_every` days. Holding s stale
between rebalances destroys the signal (verified empirically).

Reference: Avellaneda, M. & Lee, J.H. (2010). "Statistical Arbitrage in
the U.S. Equities Market." Quantitative Finance 10(7), 761-782.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)


@dataclass
class StatArbConfig:
    pca_window: int = 252       # days for PCA / beta estimation
    n_components: int = 15      # number of PCs to use as factors
    ar_window: int = 60         # days for OU AR(1) fit
    s_open_long: float = -1.25
    s_close_long: float = -0.50
    s_open_short: float = 1.25
    s_close_short: float = 0.50
    kappa_min: float = 252 / 30 # require mean reversion within 30 days
    refit_every: int = 21       # rebalance PCA every N days (monthly)


def _eigenportfolio_weights(
    returns_window: pd.DataFrame, k: int,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build top-k eigenportfolio weights in dollar space.

    Returns
    -------
    weights : DataFrame (names × k) of dollar weights
    used_names : list of names included (no NaN in window)
    """
    R = returns_window.dropna(axis=1, how="any")
    if R.shape[1] < k + 1 or R.shape[0] < 30:
        return pd.DataFrame(), []

    sigma = R.std()
    sigma[sigma < 1e-8] = 1e-8
    Z = (R - R.mean()) / sigma
    C = Z.cov().values
    w, v = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1][:k]
    eigvecs = v[:, idx]                # PC loadings on z-scored returns

    # dollar-space weights: w_i / sigma_i. Then normalize each PC to
    # unit gross so factor returns are interpretable as portfolio returns.
    dollar_w = eigvecs / sigma.values[:, None]
    norm = np.abs(dollar_w).sum(axis=0, keepdims=True)
    norm[norm < 1e-12] = 1.0
    dollar_w = dollar_w / norm
    weights = pd.DataFrame(
        dollar_w, index=R.columns,
        columns=[f"PC{i+1}" for i in range(k)],
    )
    return weights, list(R.columns)


def _fit_ou_sscore(X: np.ndarray) -> tuple[float, float]:
    """
    Given a cumulative residual return series X, fit AR(1):
      X_{t+1} = a + b * X_t + zeta
    and compute the current s-score and mean reversion speed kappa.
    Returns (NaN, 0) if not mean-reverting.
    """
    if len(X) < 30:
        return np.nan, 0.0
    X0 = X[:-1]; X1 = X[1:]
    X0c = X0 - X0.mean(); X1c = X1 - X1.mean()
    den = float(X0c @ X0c)
    if den < 1e-12:
        return np.nan, 0.0
    b = float((X0c @ X1c) / den)
    a = float(X1.mean() - b * X0.mean())
    if b <= 0 or b >= 1:
        return np.nan, 0.0
    resid = X1 - (a + b * X0)
    var_z = float(np.var(resid, ddof=1))
    kappa = -np.log(b) * 252.0
    m = a / (1.0 - b)
    sigma_eq2 = var_z / (1.0 - b * b)
    if sigma_eq2 <= 0:
        return np.nan, 0.0
    sigma_eq = np.sqrt(sigma_eq2)
    s = (X[-1] - m) / sigma_eq
    return float(s), float(kappa)


def compute_sscores(
    returns: pd.DataFrame, cfg: StatArbConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk forward through time. PCA + betas are refit every
    `refit_every` days. Residual returns and s-scores are computed
    every day to avoid stale-signal destruction.
    """
    dates = returns.index
    names = list(returns.columns)
    n = len(dates)
    R = returns.values  # (T × N)

    s_scores = pd.DataFrame(np.nan, index=dates, columns=names)
    kappas = pd.DataFrame(0.0, index=dates, columns=names)

    eig_w: np.ndarray | None = None      # (N × K)
    eig_active: np.ndarray | None = None # mask over names in PCA window
    betas: np.ndarray | None = None      # (N × K) per-name factor loadings
    last_refit = -10**9

    for t_idx in range(cfg.pca_window, n):
        # Refit PCA + betas if due
        if t_idx - last_refit >= cfg.refit_every:
            window = returns.iloc[t_idx - cfg.pca_window : t_idx]
            wts, used = _eigenportfolio_weights(window, cfg.n_components)
            if wts.empty:
                continue
            used_set = set(used)
            eig_active = np.array([nm in used_set for nm in names])
            W = np.zeros((len(names), cfg.n_components))
            for i, nm in enumerate(names):
                if nm in wts.index:
                    W[i] = wts.loc[nm].values
            eig_w = W
            R_win = window.fillna(0).values
            F = R_win @ W                     # factor returns over window
            Fc = F - F.mean(axis=0)
            Rc = R_win - R_win.mean(axis=0)
            FtF_inv = np.linalg.pinv(Fc.T @ Fc)
            B = (FtF_inv @ Fc.T @ Rc).T       # (N × K)
            betas = B
            last_refit = t_idx

        if eig_w is None or betas is None:
            continue

        # Compute residual returns over the last ar_window days
        ar_start = max(0, t_idx - cfg.ar_window + 1)
        ar_end = t_idx + 1
        R_ar = R[ar_start:ar_end]
        R_ar_filled = np.where(np.isnan(R_ar), 0.0, R_ar)
        F_ar = R_ar_filled @ eig_w
        resid = R_ar_filled - F_ar @ betas.T  # (T_ar × N)

        # s-score per active name from cumulative residual
        for i in range(len(names)):
            if not eig_active[i]:
                continue
            X = np.cumsum(resid[:, i])
            s, k = _fit_ou_sscore(X)
            s_scores.iat[t_idx, i] = s
            kappas.iat[t_idx, i] = k

        if t_idx % 500 == 0:
            LOG.info(f"  t={dates[t_idx].date()}  "
                     f"({t_idx}/{n})  active={int(eig_active.sum())}")

    n_active = int(s_scores.notna().sum().sum())
    LOG.info(f"S-scores filled: {n_active} / "
             f"{s_scores.shape[0] * s_scores.shape[1]}")
    return s_scores, kappas


def sscore_positions(
    s_scores: pd.DataFrame, kappas: pd.DataFrame, cfg: StatArbConfig,
) -> pd.DataFrame:
    """
    State-machine positions: enter at |s| > threshold, hold until exit.
    Kept for reference; in practice the cross-sectional version
    (`xsection_positions`) is more robust.
    """
    pos = pd.DataFrame(0.0, index=s_scores.index, columns=s_scores.columns)
    state = np.zeros(len(s_scores.columns), dtype=np.int8)

    s_arr = s_scores.values
    k_arr = kappas.values

    for t_idx in range(len(s_scores)):
        for i in range(s_scores.shape[1]):
            s = s_arr[t_idx, i]
            k = k_arr[t_idx, i]
            if np.isnan(s):
                continue
            if k < cfg.kappa_min:
                state[i] = 0
            else:
                st = state[i]
                if st == 0:
                    if s < cfg.s_open_long:
                        state[i] = 1
                    elif s > cfg.s_open_short:
                        state[i] = -1
                elif st == 1:
                    if s > cfg.s_close_long:
                        state[i] = 0
                elif st == -1:
                    if s < cfg.s_close_short:
                        state[i] = 0
            pos.iat[t_idx, i] = float(state[i])
    return pos


def xsection_positions(
    s_scores: pd.DataFrame,
    kappas: pd.DataFrame,
    cfg: StatArbConfig,
    quantile: float = 0.2,
) -> pd.DataFrame:
    """
    Cross-sectional positions: each day, long the bottom-`quantile` of
    s-scores (most negative => most depressed residual => buy candidate)
    and short the top-`quantile`. Names with insufficient mean-reversion
    speed (kappa < kappa_min) are excluded.

    This is the version most stat arb shops actually use. It ensures the
    portfolio is balanced in count every day rather than driven by
    absolute threshold crossings, which avoids the all-in/all-out
    pathology of the state-machine approach.
    """
    pos = pd.DataFrame(0.0, index=s_scores.index, columns=s_scores.columns)
    s_arr = s_scores.values
    k_arr = kappas.values

    for t_idx in range(len(s_scores)):
        s_row = s_arr[t_idx]
        k_row = k_arr[t_idx]
        # mask: only names with valid s and sufficient kappa
        ok = (~np.isnan(s_row)) & (k_row >= cfg.kappa_min)
        n_ok = int(ok.sum())
        if n_ok < 10:
            continue
        # cross-sectional thresholds
        s_valid = s_row[ok]
        lo = np.quantile(s_valid, quantile)
        hi = np.quantile(s_valid, 1 - quantile)
        # negative s -> long (mean reversion expects bounce up)
        # positive s -> short
        long_mask = ok & (s_row <= lo)
        short_mask = ok & (s_row >= hi)
        row = np.zeros_like(s_row)
        row[long_mask] = 1.0
        row[short_mask] = -1.0
        pos.iloc[t_idx] = row
    return pos


def short_term_reversal_signal(
    returns: pd.DataFrame, lookback: int = 5, quantile: float = 0.2,
) -> pd.DataFrame:
    """
    Baseline short-term reversal: each day, rank stocks by their last
    `lookback`-day cumulative return; long the worst (bottom quantile),
    short the best (top quantile). This is the simplest mean-reversion
    strategy in the literature (Jegadeesh 1990, Lehmann 1990).
    """
    past = returns.rolling(lookback).sum()
    pos = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    for t in past.index:
        row = past.loc[t]
        if row.notna().sum() < 10:
            continue
        lo = row.quantile(quantile)
        hi = row.quantile(1 - quantile)
        out = pd.Series(0.0, index=row.index)
        out[row <= lo] = 1.0   # worst performers: long (bet on reversal)
        out[row >= hi] = -1.0  # best performers: short
        pos.loc[t] = out
    return pos
