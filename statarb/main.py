"""
main.py - Orchestrates the full statarb pipeline.

Run:
    python -m statarb.main          (from project root)
    python statarb/main.py          (direct)
"""

from __future__ import annotations

import sys
import io
import matplotlib.pyplot as plt

from statarb.data_loader import load_pair
from statarb.spread_engine import run_spread_analysis

# Force UTF-8 output on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# -- Config ------------------------------------------------------------------
TICKER_Y = "INFY"
TICKER_X = "WIT"
LOOKBACK_YEARS = 2
ZSCORE_WINDOW = 60
ENTRY_THRESHOLD = 2.0
EXIT_THRESHOLD = 0.5
STOP_THRESHOLD = 3.5

SEP = "-" * 52


def main() -> None:
    print(f"Loading {TICKER_Y} / {TICKER_X} ({LOOKBACK_YEARS}y daily) ...")
    y, x = load_pair(TICKER_Y, TICKER_X, lookback_years=LOOKBACK_YEARS)
    print(f"  {len(y)} trading days  |  {y.index[0].date()} to {y.index[-1].date()}")

    ols, adf, zscore, fig = run_spread_analysis(
        y, x,
        zscore_window=ZSCORE_WINDOW,
        ticker_y=TICKER_Y,
        ticker_x=TICKER_X,
    )

    print(f"\nOLS\n{SEP}")
    print(f"  alpha (intercept) : {ols.alpha:+.4f}")
    print(f"  beta (hedge ratio): {ols.beta:+.4f}")
    print(f"  R-squared         : {ols.r_squared:.4f}")

    print(f"\nADF stationarity test\n{SEP}")
    print(f"  Statistic : {adf.statistic:.4f}")
    print(f"  p-value   : {adf.p_value:.4f}")
    for pct, cv in adf.critical_values.items():
        print(f"  CV {pct:>4s}   : {cv:.4f}")
    conclusion = "STATIONARY (p < 0.05)" if adf.is_stationary else "NON-STATIONARY (p >= 0.05)"
    print(f"  Conclusion: {conclusion}")

    print(f"\nZ-score (last 5 observations)\n{SEP}")
    print(zscore.dropna().tail(5).to_string())

    current_z = zscore.dropna().iloc[-1]
    if abs(current_z) >= STOP_THRESHOLD:
        signal = "STOP ZONE"
    elif abs(current_z) >= ENTRY_THRESHOLD:
        direction = "SHORT spread" if current_z > 0 else "LONG spread"
        signal = f"ENTRY SIGNAL ({direction})"
    elif abs(current_z) <= EXIT_THRESHOLD:
        signal = "EXIT / FLAT zone"
    else:
        signal = "Neutral - no signal"

    print(f"\n  Current z-score: {current_z:+.3f}  =>  {signal}")

    plt.show()


if __name__ == "__main__":
    main()
