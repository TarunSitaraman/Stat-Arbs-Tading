"""
spread_engine.py — OLS regression, spread construction, rolling z-score, ADF test.

Conventions:
    spread = Y - β·X - α
    z-score = (spread - rolling_mean) / rolling_std
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OLSResult:
    alpha: float
    beta: float
    spread: pd.Series
    residuals: pd.Series
    r_squared: float


@dataclass(frozen=True)
class ADFResult:
    statistic: float
    p_value: float
    critical_values: dict[str, float]
    is_stationary: bool  # True if p < 0.05


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def run_ols(y: pd.Series, x: pd.Series) -> OLSResult:
    """Fit OLS regression Y = α + β·X and return coefficients + spread.

    Parameters
    ----------
    y:
        Dependent price series (e.g. INFY).
    x:
        Independent price series (e.g. WIT).

    Returns
    -------
    OLSResult
        Fitted parameters and the resulting spread series.
    """
    if not y.index.equals(x.index):
        raise ValueError("y and x must share the same DatetimeIndex")

    x_const = sm.add_constant(x)
    model = sm.OLS(y, x_const).fit()

    alpha: float = float(model.params.iloc[0])
    beta: float = float(model.params.iloc[1])
    residuals: pd.Series = model.resid
    spread = y - beta * x - alpha
    spread.name = "spread"

    return OLSResult(
        alpha=alpha,
        beta=beta,
        spread=spread,
        residuals=residuals,
        r_squared=float(model.rsquared),
    )


def rolling_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Compute a rolling z-score of the spread.

    z = (spread − rolling_mean) / rolling_std

    The first (window − 1) values are NaN by definition.

    Parameters
    ----------
    spread:
        The spread series from `run_ols`.
    window:
        Look-back window in trading days.

    Returns
    -------
    pd.Series
        Z-score series aligned to the spread index.
    """
    mu = spread.rolling(window).mean()
    sigma = spread.rolling(window).std(ddof=1)
    z = (spread - mu) / sigma
    z.name = "zscore"
    return z


def run_adf(spread: pd.Series, max_lags: int | None = None) -> ADFResult:
    """Run the Augmented Dickey-Fuller test on the spread.

    Parameters
    ----------
    spread:
        The spread series to test for stationarity.
    max_lags:
        Maximum number of lags to include. None lets statsmodels choose via AIC.

    Returns
    -------
    ADFResult
        Test statistic, p-value, critical values, and a boolean flag.
    """
    clean = spread.dropna()
    stat, pval, _, _, crit, _ = adfuller(clean, maxlag=max_lags, autolag="AIC")
    return ADFResult(
        statistic=float(stat),
        p_value=float(pval),
        critical_values={k: float(v) for k, v in crit.items()},
        is_stationary=pval < 0.05,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_spread(
    spread: pd.Series,
    zscore: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 3.5,
    ticker_y: str = "Y",
    ticker_x: str = "X",
) -> plt.Figure:
    """Plot spread level and rolling z-score with signal bands.

    Parameters
    ----------
    spread:
        Spread series (Y − β·X − α).
    zscore:
        Rolling z-score of the spread.
    entry_threshold:
        |z| level at which a trade is entered.
    exit_threshold:
        |z| level at which a trade is exited.
    stop_threshold:
        |z| level at which a stop-loss triggers.
    ticker_y, ticker_x:
        Labels used in the plot title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, (ax_spread, ax_z) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"hspace": 0.08}
    )
    fig.suptitle(
        f"Spread: {ticker_y} − β·{ticker_x}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ── Spread panel ────────────────────────────────────────────────────────
    ax_spread.plot(spread.index, spread, color="#1f77b4", lw=1.2, label="Spread")
    ax_spread.axhline(spread.mean(), color="crimson", ls="--", lw=1.0, label="Mean")
    ax_spread.fill_between(
        spread.index,
        spread.mean() - spread.std(),
        spread.mean() + spread.std(),
        alpha=0.08,
        color="crimson",
        label="±1 σ",
    )
    ax_spread.set_ylabel("Spread (USD)")
    ax_spread.legend(loc="upper left", fontsize=9)
    ax_spread.grid(axis="y", ls=":", alpha=0.4)

    # ── Z-score panel ────────────────────────────────────────────────────────
    ax_z.plot(zscore.index, zscore, color="#2ca02c", lw=1.2, label="Z-score")
    ax_z.axhline(0, color="black", lw=0.8)

    band_specs = [
        (entry_threshold, "orange", f"Entry ±{entry_threshold}"),
        (exit_threshold, "steelblue", f"Exit ±{exit_threshold}"),
        (stop_threshold, "red", f"Stop ±{stop_threshold}"),
    ]
    for level, color, label in band_specs:
        ax_z.axhline(level, color=color, ls="--", lw=1.0, label=label)
        ax_z.axhline(-level, color=color, ls="--", lw=1.0)

    ax_z.set_ylabel("Z-score")
    ax_z.legend(loc="upper left", fontsize=9, ncol=2)
    ax_z.grid(axis="y", ls=":", alpha=0.4)

    # ── X-axis formatting ────────────────────────────────────────────────────
    ax_z.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax_z.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

    return fig


# ---------------------------------------------------------------------------
# High-level runner
# ---------------------------------------------------------------------------


def run_spread_analysis(
    y: pd.Series,
    x: pd.Series,
    zscore_window: int = 60,
    ticker_y: str = "Y",
    ticker_x: str = "X",
) -> tuple[OLSResult, ADFResult, pd.Series, plt.Figure]:
    """Full spread pipeline: OLS → ADF → z-score → plot.

    Parameters
    ----------
    y, x:
        Aligned price series.
    zscore_window:
        Rolling window for z-score computation.
    ticker_y, ticker_x:
        Labels for the plot.

    Returns
    -------
    (ols_result, adf_result, zscore, fig)
    """
    ols = run_ols(y, x)
    adf = run_adf(ols.spread)
    z = rolling_zscore(ols.spread, window=zscore_window)
    fig = plot_spread(
        ols.spread,
        z,
        ticker_y=ticker_y,
        ticker_x=ticker_x,
    )
    return ols, adf, z, fig
