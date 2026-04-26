"""
dashboard.py - Streamlit dashboard for live signals and backtest analysis.

Run:
    streamlit run statarb/dashboard.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from statarb.backtester import BacktestResult, run_backtest, plot_backtest
from statarb.data_loader import load_pair
from statarb.ou_estimator import OUParams, ValidationResult, estimate_ou, validate_ou_params
from statarb.signal_generator import (
    SignalEvent,
    Trade,
    extract_trades,
    generate_signals,
    get_current_signal,
    summarise_signals,
)
from statarb.spread_engine import OLSResult, run_adf, run_ols, rolling_zscore, plot_spread

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="StatArb Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.signal-badge {
    padding: 14px 24px;
    border-radius: 10px;
    text-align: center;
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: 1px;
    color: white;
    margin-bottom: 8px;
}
.signal-enter-long  { background: #28a745; }
.signal-enter-short { background: #dc3545; }
.signal-exit        { background: #007bff; }
.signal-hold        { background: #6c757d; }
.signal-flat        { background: #adb5bd; color: #333; }
.metric-label { font-size: 0.78rem; color: #888; margin-bottom: 2px; }
.metric-value { font-size: 1.3rem; font-weight: 600; }
.pass-badge { color: #28a745; font-weight: 700; }
.fail-badge { color: #dc3545; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Configuration")

    ticker_y = st.text_input("Leg Y — dependent", "INFY")
    ticker_x = st.text_input("Leg X — independent", "WIT")
    lookback = st.slider("Lookback (years)", 1, 5, 2)
    zscore_window = st.slider("Z-score window (days)", 20, 120, 60, step=5)

    st.divider()
    st.subheader("Signal thresholds")
    entry_threshold = st.number_input("Entry |z|", value=2.0, step=0.1, format="%.1f")
    exit_threshold = st.number_input("Exit |z|", value=0.5, step=0.1, format="%.1f")
    stop_threshold = st.number_input("Stop |z|", value=3.5, step=0.1, format="%.1f")

    st.divider()
    st.subheader("Backtest parameters")
    initial_capital = st.number_input("Initial capital ($)", value=100_000, step=10_000)
    capital_per_trade = st.number_input("Capital per trade ($)", value=10_000, step=1_000)
    cost_bps = st.number_input("Cost per leg (bps)", value=5.0, step=0.5, format="%.1f")

    st.divider()
    refresh = st.button("Refresh Data", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Cached pipeline
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3_600, show_spinner="Fetching prices and running pipeline...")
def run_pipeline(
    t_y: str, t_x: str, lookback_yrs: int, z_window: int,
    entry_thr: float, exit_thr: float, stop_thr: float,
    init_cap: float, cap_per_trade: float, bps: float,
) -> tuple[
    pd.Series, pd.Series, OLSResult, pd.Series,
    OUParams, ValidationResult,
    list[SignalEvent], list[Trade], dict, BacktestResult,
]:
    y, x = load_pair(t_y, t_x, lookback_years=lookback_yrs)
    ols = run_ols(y, x)
    zscore = rolling_zscore(ols.spread, window=z_window)
    ou = estimate_ou(ols.spread)
    validation = validate_ou_params(ou)
    signals = generate_signals(zscore, ols.spread, entry_thr, exit_thr, stop_thr)
    trades = extract_trades(signals, stop_threshold=stop_thr)
    summary = summarise_signals(trades)
    result = run_backtest(
        signals=signals, y=y, x=x, beta=ols.beta,
        initial_capital=init_cap, capital_per_trade=cap_per_trade, cost_bps=bps,
    )
    return y, x, ols, zscore, ou, validation, signals, trades, summary, result


if refresh:
    st.cache_data.clear()

try:
    y, x, ols, zscore, ou, validation, signals, trades, summary, bt = run_pipeline(
        ticker_y, ticker_x, lookback, zscore_window,
        entry_threshold, exit_threshold, stop_threshold,
        float(initial_capital), float(capital_per_trade), cost_bps,
    )
except Exception as exc:
    st.error(f"Pipeline failed: {exc}")
    st.stop()

current = signals[-1] if signals else None
adf = run_adf(ols.spread)
m = bt.metrics

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title(f"StatArb Monitor — {ticker_y} / {ticker_x}")
st.caption(
    f"Data: {y.index[0].date()} to {y.index[-1].date()}  |  "
    f"{len(y)} trading days  |  "
    f"Z-window: {zscore_window}d  |  "
    f"Beta: {ols.beta:.4f}"
)

# ---------------------------------------------------------------------------
# Live signal banner + top KPIs
# ---------------------------------------------------------------------------

if current is not None:
    signal_css = {
        "enter_long": "signal-enter-long",
        "enter_short": "signal-enter-short",
        "exit": "signal-exit",
        "hold": "signal-hold",
        "flat": "signal-flat",
    }.get(current.signal, "signal-flat")

    signal_label = {
        "enter_long": "ENTER LONG",
        "enter_short": "ENTER SHORT",
        "exit": "EXIT",
        "hold": "HOLD",
        "flat": "FLAT",
    }.get(current.signal, current.signal.upper())

    st.markdown(
        f'<div class="signal-badge {signal_css}">'
        f'{signal_label} &nbsp;·&nbsp; {current.date.date()}'
        f'</div>',
        unsafe_allow_html=True,
    )

col1, col2, col3, col4, col5, col6 = st.columns(6)

z_val = current.z if current else float("nan")
z_delta = None
if len(signals) >= 2:
    z_delta = current.z - signals[-2].z

col1.metric("Z-score", f"{z_val:+.3f}", delta=f"{z_delta:+.3f}" if z_delta is not None else None)
col2.metric("Spread", f"{current.spread:+.4f}" if current else "—")
col3.metric("Half-life", f"{ou.half_life:.1f} d")
col4.metric("Total return", f"{m.total_return:+.2%}")
col5.metric("Sharpe", f"{m.sharpe:.3f}")
col6.metric("Max drawdown", f"{m.max_drawdown:.2%}")

st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_spread, tab_ou, tab_backtest, tab_trades = st.tabs(
    ["Spread Analysis", "OU Parameters", "Backtest", "Trade Log"]
)

# ── Tab 1: Spread Analysis ────────────────────────────────────────────────
with tab_spread:
    c1, c2 = st.columns([3, 1])

    with c1:
        fig_spread = plot_spread(
            ols.spread, zscore,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            stop_threshold=stop_threshold,
            ticker_y=ticker_y,
            ticker_x=ticker_x,
        )
        st.pyplot(fig_spread, use_container_width=True)

    with c2:
        st.subheader("OLS Regression")
        st.metric("Alpha", f"{ols.alpha:+.4f}")
        st.metric("Beta", f"{ols.beta:+.4f}")
        st.metric("R²", f"{ols.r_squared:.4f}")

        st.subheader("ADF Test")
        adf_status = (
            '<span class="pass-badge">STATIONARY</span>'
            if adf.is_stationary else
            '<span class="fail-badge">NON-STATIONARY</span>'
        )
        st.markdown(f"Status: {adf_status}", unsafe_allow_html=True)
        st.write(f"Statistic: `{adf.statistic:.4f}`")
        st.write(f"p-value: `{adf.p_value:.4f}`")
        for pct, cv in adf.critical_values.items():
            st.write(f"CV {pct}: `{cv:.4f}`")

# ── Tab 2: OU Parameters ─────────────────────────────────────────────────
with tab_ou:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Estimated Parameters")
        ou_df = pd.DataFrame(
            {
                "Parameter": ["mu (equilibrium)", "theta (1/yr)", "sigma", "half_life (days)", "ou_std"],
                "Value": [
                    f"{ou.mu:+.6f}",
                    f"{ou.theta:.4f}",
                    f"{ou.sigma:.6f}",
                    f"{ou.half_life:.2f}",
                    f"{ou.ou_std:.6f}",
                ],
            }
        )
        st.dataframe(ou_df, hide_index=True, use_container_width=True)

    with c2:
        st.subheader("Validation")
        if validation.is_valid:
            st.success(f"**PASS** — {validation.reason}")
        else:
            st.error(f"**FAIL** — {validation.reason}")

        st.subheader("Half-life interpretation")
        st.write(
            f"At the current speed of mean reversion (θ = {ou.theta:.2f}/yr), "
            f"a deviation from equilibrium decays to 50% of its original size "
            f"in approximately **{ou.half_life:.1f} trading days** (~{ou.half_life / 21:.1f} months)."
        )
        st.write(
            f"The steady-state spread dispersion (σ_OU = {ou.ou_std:.4f}) "
            f"suggests that a ±2σ move corresponds to a spread deviation of "
            f"**±{2 * ou.ou_std:.4f}**."
        )

# ── Tab 3: Backtest ──────────────────────────────────────────────────────
with tab_backtest:
    fig_bt = plot_backtest(bt, signals, ticker_y=ticker_y, ticker_x=ticker_x)
    st.pyplot(fig_bt, use_container_width=True)

    st.subheader("Performance Summary")
    cols = st.columns(4)

    metrics_left = [
        ("Initial capital", f"${m.initial_capital:,.0f}"),
        ("Final capital", f"${m.final_capital:,.2f}"),
        ("Total P&L", f"${m.total_pnl_dollars:+,.2f}"),
        ("Total return", f"{m.total_return:+.2%}"),
        ("CAGR", f"{m.cagr:+.2%}"),
    ]
    metrics_right = [
        ("Sharpe ratio", f"{m.sharpe:.3f}"),
        ("Max drawdown", f"{m.max_drawdown:.2%}"),
        ("Calmar ratio", f"{m.calmar:.3f}"),
        ("Win rate", f"{m.win_rate:.1%}" if m.win_rate is not None else "N/A"),
        ("Profit factor", f"{m.profit_factor:.3f}" if m.profit_factor is not None else "N/A"),
    ]
    metrics_extra = [
        ("Num trades", str(m.num_trades)),
        ("Avg hold", f"{m.avg_hold_days:.1f} d" if m.avg_hold_days else "N/A"),
        ("Stopped out", str(m.num_stopped_out)),
        ("Open positions", str(m.num_open)),
    ]

    with cols[0]:
        st.subheader("Returns")
        for label, val in metrics_left:
            st.write(f"**{label}:** {val}")
    with cols[1]:
        st.subheader("Risk")
        for label, val in metrics_right:
            st.write(f"**{label}:** {val}")
    with cols[2]:
        st.subheader("Activity")
        for label, val in metrics_extra:
            st.write(f"**{label}:** {val}")
    with cols[3]:
        st.subheader("Daily returns")
        st.area_chart(bt.daily_returns, height=220)

# ── Tab 4: Trade Log ─────────────────────────────────────────────────────
with tab_trades:
    rows = []
    for t in trades:
        rows.append({
            "Entry date": t.entry_date.date(),
            "Exit date": t.exit_date.date() if t.exit_date else "open",
            "Direction": t.direction.upper(),
            "Entry z": round(t.entry_z, 3),
            "Exit z": round(t.exit_z, 3) if t.exit_z is not None else None,
            "Entry spread": round(t.entry_spread, 4),
            "Exit spread": round(t.exit_spread, 4) if t.exit_spread is not None else None,
            "Spread P&L": round(t.pnl, 4) if t.pnl is not None else None,
            "Days held": t.days_held,
            "Exit reason": t.exit_reason or "open",
            "Status": "open" if t.is_open else "closed",
        })

    trades_df = pd.DataFrame(rows)

    def _highlight_row(row: pd.Series) -> list[str]:
        if row["Status"] == "open":
            return ["background-color: #fff3cd"] * len(row)
        if row["Exit reason"] == "stop_loss":
            return ["background-color: #fde8e8"] * len(row)
        if row.get("Spread P&L") is not None and row["Spread P&L"] > 0:
            return ["background-color: #e8f5e9"] * len(row)
        return ["background-color: #fde8e8"] * len(row)

    styled = trades_df.style.apply(_highlight_row, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.caption(
        "Green = profitable close   Red = loss or stop-out   Yellow = open position"
    )
