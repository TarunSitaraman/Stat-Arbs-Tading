"""
backtester.py - Capital simulation, P&L accounting, and performance metrics.

Consumes SignalEvents from signal_generator.py and price series to produce
a daily mark-to-market equity curve and a full set of performance metrics.

Position sizing convention:
    Each trade allocates `capital_per_trade` dollars to the INFY leg.
    The WIT leg is sized as beta * n_units automatically.
    n_units = floor(capital_per_trade / INFY_price_at_entry)

Transaction cost convention:
    `cost_bps` basis points charged per leg.
    Entry: 2 legs (buy INFY + sell WIT, or reverse).
    Exit : 2 legs.  Total round-trip cost = 4 * cost_bps on notional.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statarb.signal_generator import SignalEvent, Trade, extract_trades, summarise_signals


_TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestMetrics:
    initial_capital: float
    final_capital: float
    total_return: float       # e.g. 0.12 = +12%
    cagr: float               # annualised compound growth
    sharpe: float             # annualised, risk-free = 0
    max_drawdown: float       # e.g. -0.08 = -8% peak-to-trough
    calmar: float             # cagr / |max_drawdown|, None-safe
    num_trades: int
    win_rate: float | None
    profit_factor: float | None
    avg_hold_days: float | None
    num_stopped_out: int
    total_pnl_dollars: float
    num_open: int


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.Series    # DatetimeIndex → portfolio value
    daily_returns: pd.Series   # fractional daily returns
    drawdown_series: pd.Series # running drawdown (0 to -1)
    trades: list[Trade]        # trades enriched with dollar P&L
    metrics: BacktestMetrics


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_drawdown(equity: pd.Series) -> pd.Series:
    """Compute the running drawdown as a fraction of the rolling peak."""
    peak = equity.cummax()
    dd = (equity - peak) / peak
    dd.name = "drawdown"
    return dd


def _annualised_sharpe(daily_returns: pd.Series) -> float:
    """Annualised Sharpe ratio, risk-free rate = 0."""
    std = daily_returns.std(ddof=1)
    if std == 0:
        return 0.0
    return float(daily_returns.mean() / std * math.sqrt(_TRADING_DAYS))


def _cagr(total_return: float, n_trading_days: int) -> float:
    years = n_trading_days / _TRADING_DAYS
    if years <= 0:
        return 0.0
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)


# ---------------------------------------------------------------------------
# Equity curve construction
# ---------------------------------------------------------------------------


def _build_equity_curve(
    signals: list[SignalEvent],
    y: pd.Series,
    x: pd.Series,
    beta: float,
    initial_capital: float,
    capital_per_trade: float,
    cost_bps: float,
) -> pd.Series:
    """Construct a daily mark-to-market equity curve.

    On entry days   : transaction cost is charged; no P&L yet.
    On hold days    : P&L = n_units * direction * (spread_today - spread_yesterday).
    On exit days    : final spread change P&L + exit transaction cost.
    On flat days    : equity is unchanged.

    Parameters
    ----------
    signals:
        Output of `signal_generator.generate_signals`.
    y, x:
        Price series (INFY, WIT) aligned to the signal dates.
    beta:
        Hedge ratio from the OLS fit.
    initial_capital:
        Starting portfolio value in dollars.
    capital_per_trade:
        Dollar amount allocated to the INFY leg per trade.
    cost_bps:
        Basis points charged per leg (2 legs at entry, 2 at exit).

    Returns
    -------
    pd.Series
        DatetimeIndex equity series.
    """
    daily_pnl: dict[pd.Timestamp, float] = {e.date: 0.0 for e in signals}
    position: tuple[float, float] | None = None  # (direction_sign, n_units)
    prev_spread: float | None = None

    for event in signals:
        d = event.date

        if event.signal in ("enter_long", "enter_short"):
            price_y = float(y.loc[d])
            price_x = float(x.loc[d])
            n_units = capital_per_trade / price_y
            direction_sign = 1.0 if event.signal == "enter_long" else -1.0

            notional = n_units * (price_y + beta * price_x)
            daily_pnl[d] -= 2.0 * (cost_bps / 10_000.0) * notional

            position = (direction_sign, n_units)

        elif event.signal in ("hold", "exit") and position is not None:
            direction_sign, n_units = position

            if prev_spread is not None:
                spread_change = event.spread - prev_spread
                daily_pnl[d] += n_units * direction_sign * spread_change

            if event.signal == "exit":
                price_y = float(y.loc[d])
                price_x = float(x.loc[d])
                notional = n_units * (price_y + beta * price_x)
                daily_pnl[d] -= 2.0 * (cost_bps / 10_000.0) * notional
                position = None

        prev_spread = event.spread

    pnl_series = pd.Series(daily_pnl, name="daily_pnl")
    equity = (initial_capital + pnl_series.cumsum()).rename("equity")
    return equity


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_backtest(
    signals: list[SignalEvent],
    y: pd.Series,
    x: pd.Series,
    beta: float,
    initial_capital: float = 100_000.0,
    capital_per_trade: float = 10_000.0,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Simulate the pairs trading strategy over historical data.

    Parameters
    ----------
    signals:
        Output of `signal_generator.generate_signals`.
    y, x:
        Full price series; must span the signal date range.
    beta:
        Hedge ratio from `spread_engine.run_ols`.
    initial_capital:
        Starting portfolio value in dollars.
    capital_per_trade:
        Dollar size of the INFY leg per trade (WIT sized proportionally).
    cost_bps:
        Transaction cost per leg in basis points.

    Returns
    -------
    BacktestResult
    """
    spread = pd.Series(
        {e.date: e.spread for e in signals},
        name="spread",
    )

    equity = _build_equity_curve(
        signals, y, x, beta,
        initial_capital, capital_per_trade, cost_bps,
    )

    daily_returns = equity.pct_change().fillna(0.0).rename("daily_returns")
    drawdown = _compute_drawdown(equity)

    trades = extract_trades(signals)
    summary = summarise_signals(trades)

    total_return = float(equity.iloc[-1] / initial_capital - 1.0)
    cagr = _cagr(total_return, len(equity))
    sharpe = _annualised_sharpe(daily_returns)
    max_dd = float(drawdown.min())
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else float("inf")

    metrics = BacktestMetrics(
        initial_capital=initial_capital,
        final_capital=float(equity.iloc[-1]),
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        max_drawdown=max_dd,
        calmar=calmar,
        num_trades=summary["num_trades"],
        win_rate=summary["win_rate"],
        profit_factor=summary["profit_factor"],
        avg_hold_days=summary["avg_hold_days"],
        num_stopped_out=summary["num_stopped_out"],
        total_pnl_dollars=float(equity.iloc[-1] - initial_capital),
        num_open=summary["num_open"],
    )

    return BacktestResult(
        equity_curve=equity,
        daily_returns=daily_returns,
        drawdown_series=drawdown,
        trades=trades,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_backtest(
    result: BacktestResult,
    signals: list[SignalEvent],
    ticker_y: str = "Y",
    ticker_x: str = "X",
) -> plt.Figure:
    """Three-panel figure: equity curve, drawdown, and spread z-score with trades.

    Parameters
    ----------
    result:
        Output of `run_backtest`.
    signals:
        The same signal list passed to `run_backtest`; used to overlay entries/exits.
    ticker_y, ticker_x:
        Labels for the chart title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    m = result.metrics
    fig, (ax_eq, ax_dd, ax_z) = plt.subplots(
        3, 1, figsize=(14, 11), sharex=True,
        gridspec_kw={"hspace": 0.06, "height_ratios": [3, 1, 2]},
    )
    fig.suptitle(
        f"Backtest: {ticker_y} / {ticker_x}   "
        f"Return={m.total_return:+.1%}  Sharpe={m.sharpe:.2f}  "
        f"MaxDD={m.max_drawdown:.1%}  Calmar={m.calmar:.2f}",
        fontsize=12, fontweight="bold", y=0.99,
    )

    # ── Equity curve ────────────────────────────────────────────────────────
    ax_eq.plot(result.equity_curve.index, result.equity_curve, color="#1f77b4", lw=1.5)
    ax_eq.axhline(m.initial_capital, color="grey", ls="--", lw=0.8, alpha=0.6)
    ax_eq.set_ylabel("Portfolio value ($)")
    ax_eq.yaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}")
    )
    ax_eq.grid(axis="y", ls=":", alpha=0.4)

    # Annotate completed trades on equity curve
    for t in result.trades:
        if t.is_open:
            continue
        eq_entry = result.equity_curve.get(t.entry_date)
        eq_exit = result.equity_curve.get(t.exit_date)
        if eq_entry is not None:
            ax_eq.scatter(t.entry_date, eq_entry, marker="^" if t.direction == "long" else "v",
                          color="green" if t.direction == "long" else "red",
                          s=50, zorder=5, alpha=0.8)
        if eq_exit is not None:
            color = "orange" if t.exit_reason == "stop_loss" else "steelblue"
            ax_eq.scatter(t.exit_date, eq_exit, marker="x", color=color, s=60, zorder=5)

    # ── Drawdown ─────────────────────────────────────────────────────────────
    ax_dd.fill_between(
        result.drawdown_series.index,
        result.drawdown_series * 100,
        0,
        color="crimson", alpha=0.35,
    )
    ax_dd.plot(result.drawdown_series.index, result.drawdown_series * 100,
               color="crimson", lw=0.8)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.yaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%")
    )
    ax_dd.grid(axis="y", ls=":", alpha=0.4)

    # ── Z-score with signal overlay ──────────────────────────────────────────
    zdates = [e.date for e in signals]
    zvals = [e.z for e in signals]
    ax_z.plot(zdates, zvals, color="#2ca02c", lw=1.0, alpha=0.8)
    ax_z.axhline(0, color="black", lw=0.6)
    for level, color, ls in [(2.0, "orange", "--"), (0.5, "steelblue", ":"),
                              (3.5, "red", "--"), (-2.0, "orange", "--"),
                              (-0.5, "steelblue", ":"), (-3.5, "red", "--")]:
        ax_z.axhline(level, color=color, ls=ls, lw=0.8, alpha=0.7)
    ax_z.set_ylabel("Z-score")
    ax_z.grid(axis="y", ls=":", alpha=0.4)

    # ── X-axis ───────────────────────────────────────────────────────────────
    ax_z.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax_z.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

    return fig


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from statarb.data_loader import load_pair
    from statarb.spread_engine import run_ols, rolling_zscore
    from statarb.signal_generator import generate_signals

    SEP = "-" * 56

    print("Loading INFY / WIT (2y daily) ...")
    y, x = load_pair("INFY", "WIT", lookback_years=2)
    print(f"  {len(y)} trading days  |  {y.index[0].date()} to {y.index[-1].date()}")

    ols = run_ols(y, x)
    zscore = rolling_zscore(ols.spread, window=60)
    signals = generate_signals(zscore, ols.spread)

    result = run_backtest(
        signals=signals,
        y=y,
        x=x,
        beta=ols.beta,
        initial_capital=100_000.0,
        capital_per_trade=10_000.0,
        cost_bps=5.0,
    )

    m = result.metrics

    print(f"\nCapital & Returns\n{SEP}")
    print(f"  Initial capital  : ${m.initial_capital:>12,.2f}")
    print(f"  Final capital    : ${m.final_capital:>12,.2f}")
    print(f"  Total P&L        : ${m.total_pnl_dollars:>+12,.2f}")
    print(f"  Total return     : {m.total_return:>+10.2%}")
    print(f"  CAGR             : {m.cagr:>+10.2%}")

    print(f"\nRisk Metrics\n{SEP}")
    print(f"  Sharpe ratio     : {m.sharpe:>10.3f}")
    print(f"  Max drawdown     : {m.max_drawdown:>10.2%}")
    print(f"  Calmar ratio     : {m.calmar:>10.3f}")

    print(f"\nTrade Statistics\n{SEP}")
    print(f"  Num trades       : {m.num_trades:>10}")
    wr = f"{m.win_rate:.1%}" if m.win_rate is not None else "N/A"
    pf = f"{m.profit_factor:.3f}" if m.profit_factor is not None else "N/A"
    ah = f"{m.avg_hold_days:.1f} days" if m.avg_hold_days is not None else "N/A"
    print(f"  Win rate         : {wr:>10}")
    print(f"  Profit factor    : {pf:>10}")
    print(f"  Avg hold         : {ah:>10}")
    print(f"  Stopped out      : {m.num_stopped_out:>10}")
    if m.num_open:
        print(f"  Open positions   : {m.num_open:>10}")

    print(f"\nTrade log (dollar P&L)\n{SEP}")
    header = (
        f"  {'Entry':>10}  {'Exit':>10}  {'Dir':>5}  "
        f"{'Days':>5}  {'PnL($)':>9}  {'Reason'}"
    )
    print(header)
    # Re-compute dollar PnL per trade: equity at exit minus equity just before entry.
    # Fill the predecessor of the first row with initial_capital to avoid NaN.
    equity_prev = result.equity_curve.shift(1)
    equity_prev.iloc[0] = m.initial_capital

    for t in result.trades:
        if t.is_open:
            print(
                f"  {str(t.entry_date.date()):>10}  {'(open)':>10}  "
                f"{t.direction:>5}  {'--':>5}  {'--':>9}  open"
            )
            continue
        eq_exit = float(result.equity_curve.loc[t.exit_date])  # type: ignore[index]
        eq_pre = float(equity_prev.loc[t.entry_date])
        dollar_pnl = eq_exit - eq_pre
        reason_short = "TP" if t.exit_reason == "take_profit" else "SL"
        print(
            f"  {str(t.entry_date.date()):>10}  "
            f"{str(t.exit_date.date()):>10}  "  # type: ignore[union-attr]
            f"{t.direction:>5}  "
            f"{t.days_held:>5}  "
            f"{dollar_pnl:>+9.2f}  "
            f"{reason_short}"
        )

    fig = plot_backtest(result, signals, ticker_y="INFY", ticker_x="WIT")
    plt.show()
