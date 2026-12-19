"""CHoCH pullback-retest (Boss approved v3): pattern tests."""
import numpy as np
import pandas as pd

from currency.modules.choch_pullback_retest import find_signals, simulate


def _path_df(pivots, end=90):
    closes = np.zeros(end)
    for (x0, y0), (x1, y1) in zip(pivots[:-1], pivots[1:]):
        closes[x0:x1] = np.linspace(y0, y1, x1 - x0, endpoint=False)
    closes[pivots[-1][0]:] = pivots[-1][1]
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.5
    idx = pd.date_range("2026-01-01", periods=end, freq="5min")
    return pd.DataFrame({
        "Open": opens,
        "High": np.maximum(opens, closes) + 0.3,
        "Low": np.minimum(opens, closes) - 0.3,
        "Close": closes}, index=idx)


SELL_PIVOTS = [(0, 100), (8, 117), (14, 109), (22, 127), (28, 119),
               (36, 140.5), (42, 130), (48, 142), (54, 124),
               (59, 129.3), (61, 127), (70, 114), (74, 119),
               (84, 100)]


def test_sell_pattern_entry_after_pullback_close_to_crossed_low():
    df = _path_df(SELL_PIVOTS)
    sig = find_signals(df)
    sells = sig[sig.Direction == "SELL"]
    assert len(sells) == 1
    t = sells.iloc[0]
    assert t.StrongExtreme > 142  # swing high incl. wick
    assert abs(t.CrossedLevel - 129.7) < 0.5  # HL low incl. wick
    # pullback came close to crossed low, entry after it turned
    assert t.PullbackExtreme >= t.CrossedLevel - 2.0
    assert t.EntryPos > t.PullbackPos > t.ChochPos
    assert t.Stop_Loss > t.StrongExtreme
    assert t.Take_Profit < 101  # Weak Low at origin
    assert t.Risk_to_Reward_Ratio > 1.0


def test_mirror_buy_pattern():
    df = _path_df([(x, 240 - y) for x, y in SELL_PIVOTS])
    sig = find_signals(df)
    buys = sig[sig.Direction == "BUY"]
    assert len(buys) == 1
    t = buys.iloc[0]
    assert t.Stop_Loss < t.StrongExtreme  # below Strong Low
    assert t.Take_Profit > t.Entry        # up to Weak High
    assert t.EntryPos > t.PullbackPos > t.ChochPos


def test_no_entry_when_pullback_not_close_to_crossed_low():
    pivots = [(x, 126.0 if x == 59 else y) for x, y in SELL_PIVOTS]
    sig = find_signals(_path_df(pivots))
    assert len(sig[sig.Direction == "SELL"]) == 0


def test_causality_signal_unchanged_by_future_bars():
    df = _path_df(SELL_PIVOTS)
    full = find_signals(df)
    t = full[full.Direction == "SELL"].iloc[0]
    truncated = find_signals(df.iloc[:int(t.EntryPos) + 1])
    t2 = truncated[truncated.Direction == "SELL"].iloc[0]
    for k in ("Entry", "Stop_Loss", "Take_Profit", "CrossedLevel"):
        assert t[k] == t2[k]


def test_simulate_sl_first_when_both_touched():
    idx = pd.date_range("2026-01-01", periods=3, freq="5min")
    df = pd.DataFrame({
        "Open": [100, 100, 100], "High": [101, 200, 101],
        "Low": [99, 0, 99], "Close": [100, 100, 100]}, index=idx)
    trades = pd.DataFrame([{
        "Direction": "SELL", "EntryTime": idx[0], "Entry": 100.0,
        "Stop_Loss": 110.0, "Take_Profit": 80.0,
        "Risk_to_Reward_Ratio": 2.0}])
    taken, s = simulate(trades, df)
    assert taken.iloc[0].Result == "SL"
    assert s["net_r"] == -1.0 and s["final_balance"] == 975.0
