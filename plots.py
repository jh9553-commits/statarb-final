"""Plot helpers. Uses matplotlib only; no seaborn dependency."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def equity_curve(
    pnls: dict[str, pd.Series], title: str = "Equity Curves",
    log: bool = False, save_to: str | Path | None = None,
):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, p in pnls.items():
        eq = (1 + p.fillna(0)).cumprod()
        ax.plot(eq.index, eq.values, label=name, linewidth=1.4)
    ax.set_title(title)
    ax.set_ylabel("Cumulative growth of $1")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    if log:
        ax.set_yscale("log")
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig


def drawdown_curve(
    pnls: dict[str, pd.Series], title: str = "Drawdowns",
    save_to: str | Path | None = None,
):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, p in pnls.items():
        eq = (1 + p.fillna(0)).cumprod()
        dd = eq / eq.cummax() - 1
        ax.plot(dd.index, dd.values * 100, label=name, linewidth=1.2)
    ax.set_title(title)
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig


def rolling_sharpe(
    pnl: pd.Series, window: int = 126, title: str = "Rolling 6m Sharpe",
    save_to: str | Path | None = None,
):
    rs = pnl.rolling(window).mean() / pnl.rolling(window).std() * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rs.index, rs.values, color="steelblue", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_title(title)
    ax.set_ylabel("Annualized Sharpe")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig


def regime_bars(
    decomp: pd.DataFrame, metric: str = "sharpe",
    title: str | None = None, save_to: str | Path | None = None,
):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(decomp["regime"].astype(str), decomp[metric],
           color=["#4c9a4c", "#c9a338", "#c44f4f"])
    ax.set_title(title or f"{metric.capitalize()} by regime")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig
