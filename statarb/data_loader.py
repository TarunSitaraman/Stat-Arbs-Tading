"""
data_loader.py — Fetch and cache OHLCV data via yfinance.

All prices returned are adjusted close. Cache is written as Parquet
per-ticker to avoid redundant API calls across runs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import yfinance as yf


CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _cache_path(ticker: str, start: str, end: str) -> Path:
    key = hashlib.md5(f"{ticker}-{start}-{end}".encode()).hexdigest()[:8]
    return CACHE_DIR / f"{ticker}_{key}.parquet"


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch daily adjusted close prices for each ticker.

    Parameters
    ----------
    tickers:
        List of ticker symbols, e.g. ["INFY", "WIT"].
    start:
        Start date string in "YYYY-MM-DD" format.
    end:
        End date string in "YYYY-MM-DD" format.
    force_refresh:
        If True, bypass the on-disk cache and re-download.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex, one column per ticker, containing adjusted close prices.
        Rows with any NaN dropped.
    """
    series: dict[str, pd.Series] = {}

    for ticker in tickers:
        path = _cache_path(ticker, start, end)

        if path.exists() and not force_refresh:
            s = pd.read_parquet(path).squeeze()
        else:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
            if raw.empty:
                raise ValueError(f"No data returned for {ticker!r} ({start} → {end})")
            s = raw["Close"].squeeze()
            s.name = ticker
            s.to_frame().to_parquet(path)

        s.name = ticker
        series[ticker] = s

    df = pd.DataFrame(series)
    df.index = pd.to_datetime(df.index)
    df.dropna(inplace=True)
    return df


def load_pair(
    ticker_y: str,
    ticker_x: str,
    lookback_years: int = 2,
    force_refresh: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Convenience wrapper: load a trading pair as two aligned price series.

    Parameters
    ----------
    ticker_y:
        The dependent leg (Y in the OLS regression).
    ticker_x:
        The independent leg (X in the OLS regression).
    lookback_years:
        How many years of history to fetch, counting back from today.
    force_refresh:
        Bypass cache if True.

    Returns
    -------
    (y, x) : tuple of pd.Series
        Both series share the same DatetimeIndex.
    """
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=lookback_years)

    prices = fetch_prices(
        tickers=[ticker_y, ticker_x],
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        force_refresh=force_refresh,
    )

    return prices[ticker_y], prices[ticker_x]
