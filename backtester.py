import datetime as dt
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from data.data_loader import load_es_data
from strategies.archetypes import (
    get_trend_signals,
    get_scalp_signals,
    get_mean_reversion_signals,
)


INITIAL_EQUITY: float = 50_000.0
TRAILING_DRAWDOWN_LIMIT: float = 2_000.0


def run_strategy(
    name: str,
    close: pd.Series,
    entries: pd.Series,
    exits: pd.Series,
    sl_stop: float,
    tp_stop: float,
) -> Dict[str, object]:
    portfolio = vbt.Portfolio.from_signals(
        close=close,
        entries=entries,
        exits=exits,
        init_cash=INITIAL_EQUITY,
        sl_stop=sl_stop,
        tp_stop=tp_stop,
        fees=0.0,
        direction="longonly",
    )

    equity = portfolio.value()
    running_max = equity.cummax()
    drawdown = running_max - equity
    max_dd = float(drawdown.max())

    failed_prop = max_dd > TRAILING_DRAWDOWN_LIMIT

    print(f"\n=== {name} Strategy Results ===")
    print(f"Max trailing drawdown: ${max_dd:,.2f}")
    if failed_prop:
        print(
            f"[{name}] FAILED prop challenge: "
            f"trailing drawdown ${max_dd:,.2f} > ${TRAILING_DRAWDOWN_LIMIT:,.2f}"
        )
    else:
        print(
            f"[{name}] PASSED prop challenge: "
            f"trailing drawdown ${max_dd:,.2f} within ${TRAILING_DRAWDOWN_LIMIT:,.2f} limit"
        )

    stats = portfolio.stats()
    print("\nKey performance statistics:")
    print(stats)

    return {
        "name": name,
        "portfolio": portfolio,
        "equity": equity,
        "max_drawdown": max_dd,
        "failed_prop": failed_prop,
        "stats": stats,
    }


def main() -> None:
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * 5)

    df = load_es_data(start=start, end=end, interval="1d")
    close = df["Close"]

    results = []

    trend_entries, trend_exits = get_trend_signals(close)
    results.append(
        run_strategy(
            name="Trend Following",
            close=close,
            entries=trend_entries,
            exits=trend_exits,
            sl_stop=0.01,
            tp_stop=0.03,
        )
    )

    scalp_entries, scalp_exits = get_scalp_signals(close)
    results.append(
        run_strategy(
            name="Scalping",
            close=close,
            entries=scalp_entries,
            exits=scalp_exits,
            sl_stop=0.01,
            tp_stop=0.015,
        )
    )

    mr_entries, mr_exits = get_mean_reversion_signals(close)
    results.append(
        run_strategy(
            name="Mean Reversion",
            close=close,
            entries=mr_entries,
            exits=mr_exits,
            sl_stop=0.01,
            tp_stop=0.01,
        )
    )

    any_failed = any(r["failed_prop"] for r in results)
    print("\n=== Summary ===")
    for r in results:
        status = "FAILED" if r["failed_prop"] else "PASSED"
        print(
            f"{r['name']}: {status} (max DD ${r['max_drawdown']:,.2f})"
        )

    if any_failed:
        print(
            "\nOne or more strategies failed the $2,000 trailing drawdown "
            "constraint. Review risk parameters and position sizing."
        )


if __name__ == "__main__":
    main()

