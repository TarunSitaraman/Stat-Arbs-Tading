"""
signal_generator.py - Entry/exit/stop signal logic for pairs trading.

Consumes a rolling z-score and spread series; emits SignalEvents and Trades.
No statistics or parameter estimation lives here.

Signal rules:
    z >  +ENTRY  and flat  => enter_short  (spread will contract)
    z <  -ENTRY  and flat  => enter_long   (spread will expand)
    position open, |z| < EXIT   => exit (take_profit)
    position open, |z| > STOP   => exit (stop_loss)
    otherwise                   => hold (if in position) or flat
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

ENTRY_THRESHOLD: float = 2.0
EXIT_THRESHOLD: float = 0.5
STOP_THRESHOLD: float = 3.5

Signal = Literal["enter_long", "enter_short", "exit", "hold", "flat"]
Direction = Literal["long", "short"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SignalEvent:
    date: pd.Timestamp
    signal: Signal
    z: float
    spread: float


@dataclass
class Trade:
    direction: Direction
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    entry_z: float
    exit_z: float | None
    entry_spread: float
    exit_spread: float | None
    pnl: float | None       # spread P&L at close
    exit_reason: str | None # 'take_profit' or 'stop_loss'
    days_held: int | None   # trading days from entry to exit
    is_open: bool = field(default=False)


# ---------------------------------------------------------------------------
# Core signal generation
# ---------------------------------------------------------------------------


def generate_signals(
    zscore: pd.Series,
    spread: pd.Series,
    entry_threshold: float = ENTRY_THRESHOLD,
    exit_threshold: float = EXIT_THRESHOLD,
    stop_threshold: float = STOP_THRESHOLD,
) -> list[SignalEvent]:
    """Walk the z-score series and emit one SignalEvent per trading day.

    Only rows where both zscore and spread are non-NaN are considered.
    The first (window-1) rows where z-score is NaN are silently skipped.

    Parameters
    ----------
    zscore:
        Rolling z-score from `spread_engine.rolling_zscore`.
    spread:
        Spread series from `spread_engine.run_ols`.
    entry_threshold, exit_threshold, stop_threshold:
        |z| cut-offs for entering, exiting, and stopping out.

    Returns
    -------
    list[SignalEvent]
        One event per valid trading day, in chronological order.
    """
    aligned = pd.DataFrame({"z": zscore, "spread": spread}).dropna()

    events: list[SignalEvent] = []
    position: Direction | None = None  # tracks open position state

    for date, row in aligned.iterrows():
        z = float(row["z"])
        s = float(row["spread"])

        if position is None:
            if z > entry_threshold:
                signal: Signal = "enter_short"
                position = "short"
            elif z < -entry_threshold:
                signal = "enter_long"
                position = "long"
            else:
                signal = "flat"
        else:
            if abs(z) < exit_threshold:
                signal = "exit"
                position = None
            elif abs(z) > stop_threshold:
                signal = "exit"
                position = None
            else:
                signal = "hold"

        events.append(SignalEvent(date=date, signal=signal, z=z, spread=s))

    return events


# ---------------------------------------------------------------------------
# Trade extraction
# ---------------------------------------------------------------------------


def _compute_pnl(direction: Direction, entry_spread: float, exit_spread: float) -> float:
    """P&L as spread change, signed by direction.

    Long spread profits when spread widens; short profits when it narrows.
    """
    if direction == "long":
        return exit_spread - entry_spread
    return entry_spread - exit_spread


def _exit_reason(z: float, stop_threshold: float = STOP_THRESHOLD) -> str:
    return "stop_loss" if abs(z) > stop_threshold else "take_profit"


def extract_trades(
    signals: list[SignalEvent],
    stop_threshold: float = STOP_THRESHOLD,
) -> list[Trade]:
    """Pair entry events with subsequent exit events into Trade objects.

    An entry with no matching exit (position open at end of data) is included
    with exit fields set to None and is_open=True.

    Parameters
    ----------
    signals:
        Output of `generate_signals`.
    stop_threshold:
        Used to classify the exit reason; must match the value used in
        `generate_signals`.

    Returns
    -------
    list[Trade]
        Completed and open trades in chronological order of entry.
    """
    trades: list[Trade] = []
    pending: Trade | None = None
    trading_day_idx: dict[pd.Timestamp, int] = {e.date: i for i, e in enumerate(signals)}

    for event in signals:
        if event.signal in ("enter_long", "enter_short"):
            direction: Direction = "long" if event.signal == "enter_long" else "short"
            pending = Trade(
                direction=direction,
                entry_date=event.date,
                exit_date=None,
                entry_z=event.z,
                exit_z=None,
                entry_spread=event.spread,
                exit_spread=None,
                pnl=None,
                exit_reason=None,
                days_held=None,
                is_open=True,
            )

        elif event.signal == "exit" and pending is not None:
            entry_idx = trading_day_idx[pending.entry_date]
            exit_idx = trading_day_idx[event.date]

            trades.append(Trade(
                direction=pending.direction,
                entry_date=pending.entry_date,
                exit_date=event.date,
                entry_z=pending.entry_z,
                exit_z=event.z,
                entry_spread=pending.entry_spread,
                exit_spread=event.spread,
                pnl=_compute_pnl(pending.direction, pending.entry_spread, event.spread),
                exit_reason=_exit_reason(event.z, stop_threshold),
                days_held=exit_idx - entry_idx,
                is_open=False,
            ))
            pending = None

    # Position still open at end of data
    if pending is not None:
        trades.append(pending)

    return trades


# ---------------------------------------------------------------------------
# Live signal (single latest value)
# ---------------------------------------------------------------------------


def get_current_signal(
    zscore: pd.Series,
    spread: pd.Series,
    entry_threshold: float = ENTRY_THRESHOLD,
    exit_threshold: float = EXIT_THRESHOLD,
    stop_threshold: float = STOP_THRESHOLD,
) -> SignalEvent:
    """Return the signal for the most recent observation only.

    Runs the full state machine over all history so the current position
    state is correct, then returns only the final event.

    Parameters
    ----------
    zscore, spread:
        Full history series from `spread_engine`.

    Returns
    -------
    SignalEvent
        The most recent signal event.
    """
    events = generate_signals(zscore, spread, entry_threshold, exit_threshold, stop_threshold)
    if not events:
        raise ValueError("No valid (non-NaN) observations in zscore/spread series.")
    return events[-1]


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def summarise_signals(trades: list[Trade]) -> dict:
    """Compute summary statistics over completed trades.

    Open trades (is_open=True) are excluded from all calculations.

    Parameters
    ----------
    trades:
        Output of `extract_trades`.

    Returns
    -------
    dict with keys:
        num_trades, win_rate, avg_hold_days, total_pnl,
        profit_factor, num_stopped_out, num_open
    """
    completed = [t for t in trades if not t.is_open]
    num_open = sum(1 for t in trades if t.is_open)

    if not completed:
        return {
            "num_trades": 0,
            "win_rate": None,
            "avg_hold_days": None,
            "total_pnl": 0.0,
            "profit_factor": None,
            "num_stopped_out": 0,
            "num_open": num_open,
        }

    pnls = [t.pnl for t in completed]  # type: ignore[misc]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    hold_days = [t.days_held for t in completed if t.days_held is not None]
    num_stopped = sum(1 for t in completed if t.exit_reason == "stop_loss")

    gross_profit = sum(wins) if wins else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None

    return {
        "num_trades": len(completed),
        "win_rate": len(wins) / len(completed),
        "avg_hold_days": sum(hold_days) / len(hold_days) if hold_days else None,
        "total_pnl": sum(pnls),
        "profit_factor": profit_factor,
        "num_stopped_out": num_stopped,
        "num_open": num_open,
    }


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from statarb.data_loader import load_pair
    from statarb.spread_engine import run_ols, rolling_zscore

    SEP = "-" * 60

    print("Loading INFY / WIT (2y daily) ...")
    y, x = load_pair("INFY", "WIT", lookback_years=2)
    print(f"  {len(y)} trading days  |  {y.index[0].date()} to {y.index[-1].date()}")

    ols = run_ols(y, x)
    zscore = rolling_zscore(ols.spread, window=60)

    signals = generate_signals(zscore, ols.spread)
    trades = extract_trades(signals)
    summary = summarise_signals(trades)
    current = get_current_signal(zscore, ols.spread)

    # Last 5 signal events
    print(f"\nLast 5 signal events\n{SEP}")
    for ev in signals[-5:]:
        print(f"  {ev.date.date()}  z={ev.z:+.3f}  spread={ev.spread:+.4f}  [{ev.signal}]")

    # All completed trades
    completed = [t for t in trades if not t.is_open]
    print(f"\nCompleted trades ({len(completed)})\n{SEP}")
    if completed:
        header = f"  {'Entry':>10}  {'Exit':>10}  {'Dir':>5}  {'Entry Z':>8}  {'Exit Z':>8}  {'Days':>5}  {'PnL':>8}  {'Reason'}"
        print(header)
        for t in completed:
            print(
                f"  {str(t.entry_date.date()):>10}  "
                f"{str(t.exit_date.date()):>10}  "  # type: ignore[union-attr]
                f"{t.direction:>5}  "
                f"{t.entry_z:>+8.3f}  "
                f"{t.exit_z:>+8.3f}  "  # type: ignore[arg-type]
                f"{t.days_held:>5}  "
                f"{t.pnl:>+8.4f}  "  # type: ignore[arg-type]
                f"{t.exit_reason}"
            )
    else:
        print("  (none)")

    open_trades = [t for t in trades if t.is_open]
    if open_trades:
        t = open_trades[0]
        print(f"\nOpen position\n{SEP}")
        print(f"  Direction  : {t.direction}")
        print(f"  Entry date : {t.entry_date.date()}")
        print(f"  Entry z    : {t.entry_z:+.3f}")
        print(f"  Entry spread: {t.entry_spread:+.4f}")

    # Current signal
    print(f"\nCurrent signal ({current.date.date()})\n{SEP}")
    print(f"  Signal : {current.signal}")
    print(f"  Z-score: {current.z:+.3f}")
    print(f"  Spread : {current.spread:+.4f}")

    # Summary
    print(f"\nSummary\n{SEP}")
    for k, v in summary.items():
        if v is None:
            print(f"  {k:<20}: N/A")
        elif isinstance(v, float):
            print(f"  {k:<20}: {v:.4f}")
        else:
            print(f"  {k:<20}: {v}")
