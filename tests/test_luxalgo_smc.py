"""Tests for the LuxAlgo Smart Money Concepts port
(currency/modules/luxalgo_smc.py + Strategy.LuxAlgoSMC).

The synthetic tests pin the Pine semantics that are easy to get subtly wrong
(pivot confirmation delay, BOS vs CHoCH labelling, 3-bar FVG detection). The
integration tests run the strategy through the bot's own pipeline on local
history and check the plot_df contract and the backtester.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from currency.modules import luxalgo_smc
from currency.modules.strategy import Strategy

SYMBOL = "Volatility 100 Index"
TF = "M5"
RR = 2.0


# --------------------------------------------------------------- synthetic data

def _frame(high, low, close, open_=None, freq="5min"):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    open_ = close.copy() if open_ is None else np.asarray(open_, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(close), freq=freq)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close}, index=idx)


def _structure_frame():
    """A high pivot, a break of a low pivot (BOS), then a break of the high
    pivot (CHoCH)."""
    high = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1.5, 1.5, 1.5, 1.5, 1.5,
                     6, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1], dtype=float)
    low = high - 0.3
    low[8], low[9], low[10], low[11], low[12] = 1.0, 1.2, 1.2, 1.2, 0.2
    close = high.copy()
    close[12] = 0.5
    close[13] = 6.0
    return _frame(high, low, close)


# ------------------------------------------------------------------- unit tests

def test_pivots_are_confirmed_after_the_pivot_bar():
    df = _structure_frame()
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    pivots = luxalgo_smc.swing_pivots(h, l, 3)
    assert pivots
    for p in pivots:
        assert p["confirm"] == p["pos"] + 3
        assert p["confirm"] < len(df)

    highs = [(p["pos"], p["price"]) for p in pivots if p["kind"] == "high"]
    lows = [(p["pos"], p["price"]) for p in pivots if p["kind"] == "low"]
    assert (4, 5.0) in highs
    assert (8, 1.0) in lows


def test_structure_events_label_bos_then_choch():
    df = _structure_frame()
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    pivots = luxalgo_smc.swing_pivots(h, l, 3)
    events = luxalgo_smc.structure_events(df, pivots)

    bear = [e for e in events if e["dir"] == -1]
    bull = [e for e in events if e["dir"] == 1]
    assert bear and bull
    # first break with no prior bias is a BOS
    assert bear[0]["pos"] == 12 and bear[0]["tag"] == "BOS"
    assert bear[0]["broken"] == 1.0
    # a bullish break after a bearish structure is a CHoCH
    assert bull[0]["pos"] == 13 and bull[0]["tag"] == "CHoCH"
    assert bull[0]["broken"] == 5.0
    assert bull[0]["time"] == df.index[13]
    # event times must be real index labels and never in the future
    assert all(e["time"] in df.index for e in events)


def test_bullish_fair_value_gap_detected():
    df = _frame(
        high=[10.0, 12.2, 12.6, 13.0],
        low=[9.0, 9.7, 11.5, 12.2],
        close=[9.5, 12.0, 12.5, 12.8],
        open_=[9.5, 9.8, 12.0, 12.5],
    )
    fvgs = luxalgo_smc.fair_value_gaps(df)
    bull = [f for f in fvgs if f["bias"] == 1]
    assert any(abs(f["bottom"] - 10.0) < 1e-9 and abs(f["top"] - 11.5) < 1e-9
               for f in bull)
    assert all(f["formed"] >= 2 for f in fvgs)


def test_high_volatility_bar_excludes_the_wick():
    """LuxAlgo parses a (high-low) >= 2*vol bar with high/low swapped, so the
    order block never contains the stop-run wick."""
    n = 12
    high = np.full(n, 10.0)
    low = np.full(n, 9.0)
    close = np.full(n, 9.5)
    open_ = np.full(n, 9.5)
    high[-1], low[-1], close[-1], open_[-1] = 30.0, 1.0, 9.5, 9.5
    df = _frame(high, low, close, open_)
    st = luxalgo_smc.indicator_state(df, {"ob_filter": "atr"})
    assert st["high_vol"][-1]
    assert st["parsed_high"][-1] == 1.0
    assert st["parsed_low"][-1] == 30.0


def test_empty_or_short_frame_is_safe():
    assert luxalgo_smc.find_luxalgo_smc(pd.DataFrame(), 0.01, 2.0) == []
    df = _frame([1, 2], [0.5, 1.5], [0.8, 1.8])
    assert luxalgo_smc.find_luxalgo_smc(df, 0.01, 2.0) == []


# ------------------------------------------------------------ integration tests

@pytest.fixture(scope="module")
def prepared_df():
    csv = os.path.join(ROOT, "history_data", f"{SYMBOL}_data_{TF}.csv")
    if not os.path.exists(csv):
        pytest.skip(f"no local history for {SYMBOL} {TF}")
    from currency.unified_trading import (prep_data, clean_data,
                                          detect_pivot_points)
    df = prep_data(SYMBOL, TF)
    clean_data(df, SYMBOL, timeframe=TF)
    detect_pivot_points(df, SYMBOL, timeframe=TF)
    return df


@pytest.fixture(scope="module")
def strategy(prepared_df):
    return Strategy(prepared_df, symbol=SYMBOL, timeframe=TF)


def _assert_plot_df(plot_df, index):
    assert isinstance(plot_df, pd.DataFrame)
    for col in ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
                "Risk_to_Reward_Ratio"]:
        assert col in plot_df.columns, f"missing {col}"
    if plot_df.empty:
        return
    for t in plot_df.itertuples():
        risk = abs(t.Entry - t.Stop_Loss)
        reward = abs(t.Take_Profit - t.Entry)
        assert risk > 0, "zero-risk trade"
        assert reward > 0, "zero-reward trade"
        assert (t.Stop_Loss < t.Entry < t.Take_Profit) or \
               (t.Take_Profit < t.Entry < t.Stop_Loss), \
               "SL/TP must bracket the entry"
    assert plot_df["Occurence"].isin(index).all()
    assert plot_df["Occurence"].is_unique


def test_strategy_returns_valid_plot_df(strategy, prepared_df):
    plot_df = strategy.LuxAlgoSMC(RR=RR)
    _assert_plot_df(plot_df, prepared_df.index)


def test_retest_entries_are_limit_orders(strategy):
    """Retest entries sit on the correct side of the break close: longs
    below the bar close, shorts above it."""
    plot_df = strategy.LuxAlgoSMC(RR=RR)
    if plot_df.empty:
        pytest.skip("no LuxAlgoSMC setups in dataset")
    df = strategy.dataframe
    for t in plot_df.itertuples():
        close = float(df.loc[t.Occurence, "Close"])
        if t.Stop_Loss < t.Entry:       # long
            assert t.Entry < close
        else:                            # short
            assert t.Entry > close


def test_internal_structure_flag_roundtrips(strategy):
    """Boolean strategy params survive the settings merge unchanged."""
    merged = strategy._params_for({**luxalgo_smc.DEFAULT_PARAMS,
                                   "use_internal": True})
    assert merged["use_internal"] is True
    assert merged["swings_length"] == 50


def test_run_strategy_consumes_plot_df(strategy, prepared_df):
    from currency.unified_trading import run_strategy
    plot_df = strategy.LuxAlgoSMC(RR=RR)
    if plot_df.empty:
        pytest.skip("no LuxAlgoSMC setups to backtest")
    out, wins, losses, neither = run_strategy(
        prepared_df, plot_df, RR=RR, initial_balance=1000.0,
        risk_amount=25.0, risk_type="fixed", symbol=SYMBOL,
        live_trading=False)
    assert isinstance(out, pd.DataFrame)
    assert wins + losses + neither >= 0
    if not out.empty:
        assert set(["Occurrence", "Entry", "Stop_Loss", "Take_Profit",
                    "Result", "Balance"]).issubset(out.columns)


def test_settings_can_override_params():
    s = Strategy.__new__(Strategy)
    s.symbol = SYMBOL
    s.timeframe = TF
    merged = s._params_for({"lux_ob_retrace_level": 0.5,
                            "entry_mode": "retest",
                            "made_up_key": 1})
    assert "made_up_key" in merged
    assert merged["lux_ob_retrace_level"] == 0.5
    assert merged["entry_mode"] == "retest"


def test_params_for_ignores_foreign_strategy_keys():
    p = luxalgo_smc.params_for(SYMBOL, TF)
    assert set(luxalgo_smc.DEFAULT_PARAMS).issubset(p)
    # Structure2's tuned keys must not leak into this strategy
    assert "min_expansion_ratio" not in p
    assert "ob_retrace_level" not in p


def test_strategy_copies_expose_luxalgo():
    from currency.live_trading.strategy import Strategy as LiveStrategy
    from Optimization.strategy import Strategy as OptStrategy
    assert hasattr(LiveStrategy, "LuxAlgoSMC")
    assert hasattr(OptStrategy, "LuxAlgoSMC")


def test_optimizer_registers_luxalgo():
    from currency.modules import param_optimizer as po
    assert "LuxAlgoSMC" in po.STRATEGIES
    assert list(po.STRATEGY_PARAM_BOUNDS["LuxAlgoSMC"]) == \
        po.STRATEGY_PARAM_KEYS["LuxAlgoSMC"]
    assert po.STRATEGY_PARAM_NDIMS["LuxAlgoSMC"] == 5


def test_lab_metadata_exposes_luxalgo():
    from custom_strategies.engine import builtin_metadata, BUILTIN_DESCRIPTIONS
    names = [m["name"] for m in builtin_metadata()]
    assert "LuxAlgoSMC" in names
    assert BUILTIN_DESCRIPTIONS.get("LuxAlgoSMC")


def test_parameterized_strategy_runs_luxalgo(prepared_df):
    from currency.modules.param_optimizer import ParameterizedStrategy
    sub = prepared_df.iloc[-3000:].copy()
    ps = ParameterizedStrategy(sub, {"swings_length": 50}, symbol=SYMBOL)
    plot_df = ps.LuxAlgoSMC(RR=RR)
    _assert_plot_df(plot_df, sub.index)
