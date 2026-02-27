from __future__ import annotations

from typing import Tuple

import pandas as pd
import vectorbt as vbt


def get_trend_signals(
    close: pd.Series,
    fast_window: int = 20,
    slow_window: int = 50,
) -> Tuple[pd.Series, pd.Series]:
    """
    Trend-following MA crossover (20/50) entry/exit signals.

    Risk-reward profile: approximately 1:3 (configured via sl/tp in the backtester).
    """
    fast_ma = close.rolling(window=fast_window, min_periods=fast_window).mean()
    slow_ma = close.rolling(window=slow_window, min_periods=slow_window).mean()

    entries = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    exits = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits


def get_scalp_signals(
    close: pd.Series,
    rsi_window: int = 14,
    entry_level: float = 40.0,
    exit_level: float = 60.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    RSI-based scalping signals, long-biased.

    Entries when RSI crosses above `entry_level` (default 40) from below.
    Exits when RSI crosses below `exit_level` (default 60) from above.
    Risk-reward profile: approximately 1.5:1 (configured via sl/tp in the backtester).
    """
    rsi_indicator = vbt.RSI.run(close, window=rsi_window)
    rsi = rsi_indicator.rsi

    entries = (rsi > entry_level) & (rsi.shift(1) <= entry_level)
    exits = (rsi < exit_level) & (rsi.shift(1) >= exit_level)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits


def get_mean_reversion_signals(
    close: pd.Series,
    window: int = 20,
    n_std: float = 2.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    Bollinger Band breakout mean reversion signals.

    Entries when price re-enters the band after closing below the lower band.
    Exits when price touches or crosses above the middle band.
    Risk-reward profile: approximately 1:1 (configured via sl/tp in the backtester).
    """
    bb = vbt.BBANDS.run(close, window=window, alpha=n_std / 2.0)
    lower = bb.lower
    middle = bb.middle

    below_lower = close < lower
    back_inside = close >= lower
    entries = back_inside & below_lower.shift(1).fillna(False)

    exits = close >= middle

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits

