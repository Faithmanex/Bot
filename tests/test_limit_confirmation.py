"""Limit+Confirmation: synthetic CHoCH/pullback behaviour + causality."""
import numpy as np
import pandas as pd

from currency.modules.limit_confirmation import confirm_zones, simulate


def _df(closes, start="2026-01-01"):
    closes = np.asarray(closes, dtype=float)
    opens = np.r_[closes[0], closes[:-1]]
    idx = pd.date_range(start, periods=len(closes), freq="1min")
    return pd.DataFrame({
        "Open": opens,
        "High": closes + 0.05,
        "Low": closes - 0.05,
        "Close": closes, "Volume": 100, "spread": 0.0,
    }, index=idx)


def _buy_path(pullback_low):
    # down into zone 100, lower high ~101, dip 99, CHoCH close >101,
    # peak ~103, pullback to pullback_low, continuation close >103
    path = [102, 101, 103.5, 101.5, 100.5, 101.8, 101.0, 100.2, 99.6,
            99.2, 99.9, 100.8, 101.8, 102.6, 103.4, 102.6,
            pullback_low, 101.9, 102.9, 103.6, 104.5, 105.5, 106.5,
            107.5, 108.5, 109.5, 110.5, 111.5, 112.5, 113.5]
    return _df(path)


def _zone(df):
    return pd.DataFrame([{
        "Occurence": df.index[0], "Entry": 100.0, "Stop_Loss": 98.0,
        "Take_Profit": 106.0, "Source": "Test",
    }])


def test_buy_confirmation_enters_after_pullback():
    df = _buy_path(100.8)
    trades, stats = confirm_zones(_zone(df), {"M1": df, "M5": df})
    assert stats["touched"] == 1 and stats["choch"] == 1
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["Direction"] == "BUY"
    assert t["Stop_Loss"] < t["PullbackExtreme"]  # SL beyond pullback low
    risk = t["Entry"] - t["Stop_Loss"]
    assert abs((t["Take_Profit"] - t["Entry"]) - 3 * risk) < 1e-9


def test_pullback_breaking_pre_choch_low_invalidates():
    df = _buy_path(98.9)  # below pre-CHoCH low (~99.15 with wick)
    trades, stats = confirm_zones(_zone(df), {"M1": df, "M5": df})
    assert len(trades) == 0
    assert stats["invalid_pullback"] == 1


def test_no_trade_on_touch_without_choch():
    df = _df([104, 103, 102, 101, 100.2, 99.8, 99.4, 99.0, 98.6])
    trades, stats = confirm_zones(_zone(df), {"M1": df, "M5": df})
    assert len(trades) == 0


def test_causality_truncation():
    df = _buy_path(100.8)
    full, _ = confirm_zones(_zone(df), {"M1": df, "M5": df})
    assert len(full) == 1
    entry_time = full.iloc[0]["EntryTime"]
    cut = df.index.get_loc(entry_time) + 2
    part, _ = confirm_zones(_zone(df), {"M1": df.iloc[:cut],
                                        "M5": df.iloc[:cut]})
    assert len(part) == 1
    for col in ("Entry", "Stop_Loss", "Take_Profit", "EntryTime"):
        assert str(full.iloc[0][col]) == str(part.iloc[0][col]), col


def test_simulate_one_at_a_time():
    df = _buy_path(100.8)
    trades, _ = confirm_zones(_zone(df), {"M1": df, "M5": df})
    doubled = pd.concat([trades, trades], ignore_index=True)
    taken, summary = simulate(doubled, df)
    assert summary["trades"] == 1  # overlapping duplicate skipped
