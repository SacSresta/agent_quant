from __future__ import annotations

from typing import Optional

import pandas as pd
import yfinance as yf


def handle_rollovers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder for futures contract rollover handling.

    Yahoo Finance's ES=F is a continuous contract, so this function
    currently returns the input unchanged but is kept for future
    extensions where custom stitching or back-adjustment is required.
    """
    return df


def load_es_data(
    start: str | pd.Timestamp,
    end: Optional[str | pd.Timestamp] = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download and clean historical ES=F data from Yahoo Finance.

    Parameters
    ----------
    start : str or pd.Timestamp
        Start date for the download.
    end : str or pd.Timestamp, optional
        End date for the download. If None, uses today's date.
    interval : str, default "1d"
        Data interval supported by yfinance (e.g. "1d", "1h", "5m").

    Returns
    -------
    pd.DataFrame
        Cleaned OHLCV DataFrame with a timezone-naive DatetimeIndex.
    """
    data = yf.download(
        tickers="ES=F",
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("No data downloaded for ES=F. Check date range and connectivity.")

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    if data.index.tz is not None:
        data.index = data.index.tz_convert(None)

    data = data.sort_index()

    # Normalize possible MultiIndex columns from yfinance into a flat OHLCV frame
    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        level1 = data.columns.get_level_values(1)

        if "ES=F" in level0:
            data = data.xs("ES=F", level=0, axis=1)
        elif "ES=F" in level1:
            data = data.xs("ES=F", level=1, axis=1)
        else:
            # Fall back to dropping the first level if structure is unexpected
            data = data.droplevel(0, axis=1)

    rename_map = {
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "AdjClose",
        "AdjClose": "AdjClose",
        "Volume": "Volume",
    }
    # Only attempt to rename columns that actually exist
    effective_rename_map = {k: v for k, v in rename_map.items() if k in data.columns}
    data = data.rename(columns=effective_rename_map)

    if "Close" not in data.columns:
        raise KeyError(
            f"'Close' column not found in downloaded ES=F data. "
            f"Available columns: {list(data.columns)}"
        )

    data = data.dropna(subset=["Close"])

    # Forward-fill remaining OHLCV fields where present
    ohlcv_cols = [c for c in ["Open", "High", "Low", "Volume"] if c in data.columns]
    if ohlcv_cols:
        data[ohlcv_cols] = data[ohlcv_cols].ffill()

    data = handle_rollovers(data)

    data["symbol"] = "ES=F"
    data["source"] = "yfinance"

    return data

