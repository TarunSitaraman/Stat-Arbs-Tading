"""
main.py - Full pipeline orchestrator for the statarb system.

Runs every stage in sequence, prints a structured tearsheet to stdout,
and displays all charts.  Use this for a quick end-to-end sanity check
or as a non-interactive alternative to the Streamlit dashboard.

Run:
    python -m statarb.main
    python statarb/main.py
"""

from __future__ import annotations

import io
import sys

import matplotlib.pyplot as plt

from statarb.backtester import plot_backtest, run_backtest
from statarb.data_loader import load_pair
from statarb.ou_estimator import estimate_ou, validate_ou_params
from statarb.signal_generator import (
    extract_trades,
    generate_signals,
    get_current_signal,
    summarise_signals,
)
from statarb.spread_engine import plot_spread, run_adf, run_ols, rolling_zscore

# Force UTF-8 on Windows cp1252 terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TICKER_Y = "INFY"
TICKER_X = "WIT"
LOOKBACK_YEARS = 2
ZSCORE_WINDOW = 60
ENTRY_THRESHOLD = 2.0
EXIT_THRESHOLD = 0.5
STOP_THRESHOLD = 3.5
INITIAL_CAPITAL = 100_000.0
CAPITAL_PER_TRADE = 10_000.0
COST_BPS = 5.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

W = 56  # separator width


def _sep(title: str = "") -> None:
    if title:
        pad = W - len(title) - 3
        print(f"\n-- {title} " + "-" * pad)
    else:
        print("-" * W)


def _row(label: str, value: str, width: int = 22) -> None:
    print(f"  {label:<{width}}: {value}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def main() -> None:

    # ── 1. Data ──────────────────────────────────────────────────────────────
    _sep("DATA")
    print(f"  Pair            : {TICKER_Y} / {TICKER_X}")
    print(f"  Lookback        : {LOOKBACK_YEARS} years daily")

    y, x = load_pair(TICKER_Y, TICKER_X, lookback_years=LOOKBACK_YEARS)
    print(f"  Trading days    : {len(y)}")
    print(f"  Date range      : {y.index[0].date()} to {y.index[-1].date()}")
    print(f"  {TICKER_Y} last close   : ${float(y.iloc[-1]):.2f}")
    print(f"  {TICKER_X} last close   : ${float(x.iloc[-1]):.2f}")

    # ── 2. OLS regression + spread ───────────────────────────────────────────
    _sep("OLS REGRESSION")
    ols = run_ols(y, x)
    _row("Alpha (intercept)", f"{ols.alpha:+.4f}")
    _row("Beta (hedge ratio)", f"{ols.beta:+.4f}")
    _row("R-squared", f"{ols.r_squared:.4f}")
    _row("Spread mean", f"{float(ols.spread.mean()):+.4f}")
    _row("Spread std", f"{float(ols.spread.std()):.4f}")

    # ── 3. ADF stationarity ──────────────────────────────────────────────────
    _sep("ADF STATIONARITY TEST")
    adf = run_adf(ols.spread)
    _row("Test statistic", f"{adf.statistic:.4f}")
    _row("p-value", f"{adf.p_value:.4f}")
    for pct, cv in adf.critical_values.items():
        _row(f"  Critical value {pct}", f"{cv:.4f}")
    conclusion = "STATIONARY  (p < 0.05)" if adf.is_stationary else "NON-STATIONARY  (p >= 0.05)"
    _row("Conclusion", conclusion)

    # ── 4. OU estimation ─────────────────────────────────────────────────────
    _sep("ORNSTEIN-UHLENBECK PARAMETERS")
    ou = estimate_ou(ols.spread)
    validation = validate_ou_params(ou)
    _row("mu (equilibrium)", f"{ou.mu:+.6f}")
    _row("theta (1/yr)", f"{ou.theta:.4f}")
    _row("sigma", f"{ou.sigma:.6f}")
    _row("Half-life", f"{ou.half_life:.2f} trading days")
    _row("ou_std", f"{ou.ou_std:.6f}")
    status = "PASS" if validation.is_valid else "FAIL"
    _row("Validation", f"{status}  --  {validation.reason}")

    # ── 5. Rolling z-score ───────────────────────────────────────────────────
    _sep(f"Z-SCORE  (window={ZSCORE_WINDOW}d)")
    zscore = rolling_zscore(ols.spread, window=ZSCORE_WINDOW)
    print(zscore.dropna().tail(5).to_string())

    # ── 6. Current signal ────────────────────────────────────────────────────
    _sep("CURRENT SIGNAL")
    current = get_current_signal(zscore, ols.spread, ENTRY_THRESHOLD, EXIT_THRESHOLD, STOP_THRESHOLD)
    _row("Date", str(current.date.date()))
    _row("Z-score", f"{current.z:+.3f}")
    _row("Spread", f"{current.spread:+.4f}")
    _row("Signal", current.signal.upper())

    # ── 7. Signal history ────────────────────────────────────────────────────
    _sep("SIGNAL HISTORY")
    signals = generate_signals(zscore, ols.spread, ENTRY_THRESHOLD, EXIT_THRESHOLD, STOP_THRESHOLD)
    trades = extract_trades(signals, stop_threshold=STOP_THRESHOLD)
    summary = summarise_signals(trades)

    _row("Total signal events", str(len(signals)))
    _row("Completed trades", str(summary["num_trades"]))
    _row("Open positions", str(summary["num_open"]))

    # ── 8. Backtest ──────────────────────────────────────────────────────────
    _sep("BACKTEST")
    result = run_backtest(
        signals=signals,
        y=y,
        x=x,
        beta=ols.beta,
        initial_capital=INITIAL_CAPITAL,
        capital_per_trade=CAPITAL_PER_TRADE,
        cost_bps=COST_BPS,
    )
    m = result.metrics

    print(f"\n  {'--- Returns ---':^{W - 4}}")
    _row("Initial capital", f"${m.initial_capital:>12,.2f}")
    _row("Final capital", f"${m.final_capital:>12,.2f}")
    _row("Total P&L", f"${m.total_pnl_dollars:>+12,.2f}")
    _row("Total return", f"{m.total_return:>+10.2%}")
    _row("CAGR", f"{m.cagr:>+10.2%}")

    print(f"\n  {'--- Risk ---':^{W - 4}}")
    _row("Sharpe ratio", f"{m.sharpe:>10.3f}")
    _row("Max drawdown", f"{m.max_drawdown:>10.2%}")
    _row("Calmar ratio", f"{m.calmar:>10.3f}")

    print(f"\n  {'--- Trade statistics ---':^{W - 4}}")
    wr = f"{m.win_rate:.1%}" if m.win_rate is not None else "N/A"
    pf = f"{m.profit_factor:.3f}" if m.profit_factor is not None else "N/A"
    ah = f"{m.avg_hold_days:.1f} days" if m.avg_hold_days is not None else "N/A"
    _row("Num trades", str(m.num_trades))
    _row("Win rate", wr)
    _row("Profit factor", pf)
    _row("Avg hold", ah)
    _row("Stopped out", str(m.num_stopped_out))

    # ── 9. Trade log ─────────────────────────────────────────────────────────
    _sep("TRADE LOG")
    header = (
        f"  {'Entry':>10}  {'Exit':>10}  {'Dir':>5}  "
        f"{'Days':>5}  {'Entry Z':>8}  {'Exit Z':>8}  {'Reason'}"
    )
    print(header)
    print(f"  {'-' * (W + 14)}")

    equity_prev = result.equity_curve.shift(1)
    equity_prev.iloc[0] = m.initial_capital

    for t in trades:
        if t.is_open:
            print(
                f"  {str(t.entry_date.date()):>10}  {'(open)':>10}  "
                f"{t.direction:>5}  {'--':>5}  {t.entry_z:>+8.3f}  "
                f"{'--':>8}  open"
            )
            continue
        eq_exit = float(result.equity_curve.loc[t.exit_date])
        eq_pre = float(equity_prev.loc[t.entry_date])
        dollar_pnl = eq_exit - eq_pre
        sign = "+" if dollar_pnl >= 0 else ""
        reason = "TP" if t.exit_reason == "take_profit" else "SL"
        print(
            f"  {str(t.entry_date.date()):>10}  "
            f"{str(t.exit_date.date()):>10}  "
            f"{t.direction:>5}  "
            f"{t.days_held:>5}  "
            f"{t.entry_z:>+8.3f}  "
            f"{t.exit_z:>+8.3f}  "
            f"{reason}  ({sign}${dollar_pnl:,.2f})"
        )

    # ── 10. Charts ───────────────────────────────────────────────────────────
    _sep("CHARTS")
    print("  Opening 2 figure windows ...")
    print("  Fig 1: Spread + z-score")
    print("  Fig 2: Backtest equity curve + drawdown")

    fig_spread = plot_spread(
        ols.spread, zscore,
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        stop_threshold=STOP_THRESHOLD,
        ticker_y=TICKER_Y,
        ticker_x=TICKER_X,
    )
    fig_bt = plot_backtest(result, signals, ticker_y=TICKER_Y, ticker_x=TICKER_X)

    plt.show()


if __name__ == "__main__":
    main()
