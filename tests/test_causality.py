"""Causality / no-future-leakage tests.

Signals generated from the first N bars must be identical whether or not
later bars exist. If future candles leak into pivot detection, liquidity
levels or strategy logic, truncating the data changes earlier signals.
"""
import pandas as pd

from currency.unified_trading import prep_data, clean_data, detect_pivot_points
from currency.modules.strategy import Strategy

SYMBOL = "Volatility 100 Index"
TF = "M5"
CUT = 20000
MARGIN = 500  # ignore signals this close to the cut (confirmation lag)


def _signals(df, name):
    strat = Strategy(df, symbol=SYMBOL, timeframe=TF)
    plot = getattr(strat, name)(5.0)
    if plot is None or len(plot) == 0:
        return []
    cutoff_time = df.index[CUT - MARGIN]
    rows = plot[plot["Occurence"] <= cutoff_time]
    return [
        (str(r.Occurence), round(float(r.Entry), 6),
         round(float(r.Stop_Loss), 6), round(float(r.Take_Profit), 6))
        for r in rows.itertuples()
    ]


def _prepared(n=None):
    df = prep_data(SYMBOL, TF)
    if n is not None:
        df = df.iloc[:n].copy()
    clean_data(df, SYMBOL, timeframe=TF)
    detect_pivot_points(df, SYMBOL, timeframe=TF)
    return df


def test_pivots_causal():
    full = _prepared()
    part = _prepared(CUT)
    for col in ("Is_High", "Is_Low"):
        a = full[col].iloc[:CUT - MARGIN].dropna()
        b = part[col].iloc[:CUT - MARGIN].dropna()
        assert len(a) == len(b), (col, len(a), len(b))
        assert (abs(a.values - b.values) < 1e-9).all(), col


def test_strategy_signals_causal():
    full = _prepared()
    part = _prepared(CUT)
    for name in ("Structure2", "TurtleSoup", "DiscountPremium",
                 "LuxAlgoSMC", "BreakerBlock"):
        a = _signals(full, name)
        b = _signals(part, name)
        assert a == b, f"{name}: {len(a)} full vs {len(b)} truncated signals"
        print(name, len(a), "causal signals OK")


if __name__ == "__main__":
    test_pivots_causal()
    print("pivots causal OK")
    test_strategy_signals_causal()
    print("ALL CAUSALITY TESTS PASSED")
