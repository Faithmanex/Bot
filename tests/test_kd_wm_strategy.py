"""K.D W&M ladder accounting + no-confirmation-no-entry tests."""
import pandas as pd

from currency.modules.kd_wm_strategy import simulate_ladder


def _df(rows):
    idx = pd.date_range("2026-01-01", periods=len(rows), freq="1min")
    return pd.DataFrame(rows, index=idx,
                        columns=["Open", "High", "Low", "Close"])


def _trade(direction="SELL", entry=100.0, sl=110.0, grade="A1"):
    return pd.DataFrame([{
        "Direction": direction, "Grade": grade, "Score": 4,
        "ZoneHi": 112.0, "ZoneLo": 108.0,
        "ZoneFormed": pd.Timestamp("2025-12-31"),
        "TouchTime": pd.Timestamp("2026-01-01"),
        "ConfirmTime": pd.Timestamp("2026-01-01"),
        "ConfirmLevel": 102.0,
        "EntryTime": pd.Timestamp("2026-01-01 00:00"),
        "Entry": entry, "Stop_Loss": sl, "Risk": abs(entry - sl),
        "Take_Profit": entry - 5 * abs(entry - sl)}])


def test_sell_full_ladder_to_runner():
    # 25%@1R + 25%@2R + 30%@3R + 20%@5R = .25+.5+.9+1 = 2.65R
    df = _df([(100, 101, 99, 100), (99, 99, 89, 90), (90, 91, 79, 80),
              (80, 81, 69, 70), (70, 71, 49, 50)])
    taken, s = simulate_ladder(_trade(), df)
    assert taken.iloc[0].Result == "RUNNER_5R"
    assert taken.iloc[0].PnL_R == 2.65
    assert s["final_balance"] == 1000 + 25 * 2.65


def test_sell_1r_secure_then_breakeven():
    df = _df([(100, 101, 99, 100), (99, 99, 89, 90), (90, 100.5, 88, 99)])
    taken, s = simulate_ladder(_trade(), df)
    assert taken.iloc[0].Result == "BE_after_1R"
    assert taken.iloc[0].PnL_R == 0.25


def test_sell_sl_before_1r_full_loss():
    df = _df([(100, 101, 99, 100), (100, 111, 95, 105)])
    taken, s = simulate_ladder(_trade(), df)
    assert taken.iloc[0].Result == "SL"
    assert taken.iloc[0].PnL_R == -1.0
    assert s["final_balance"] == 975.0


def test_non_a1_half_size_and_a1_only():
    df = _df([(100, 101, 99, 100), (100, 111, 95, 105)])
    taken, s = simulate_ladder(_trade(grade="non-A1"), df)
    assert s["final_balance"] == 987.5  # half of $25 risk
    taken2, s2 = simulate_ladder(_trade(grade="non-A1"), df, a1_only=True)
    assert s2["trades"] == 0


def test_buy_ladder_3r_then_be():
    # buy 100 SL90: 1R110 2R120 3R130 banked, runner BE at 100
    # pnl = .25 + .5 + .9 = 1.65R
    df = _df([(100, 101, 99, 100), (101, 111, 100, 110),
              (110, 121, 109, 120), (120, 131, 119, 130),
              (130, 131, 99, 100)])
    taken, s = simulate_ladder(
        _trade(direction="BUY", entry=100.0, sl=90.0), df)
    assert taken.iloc[0].PnL_R == 1.65
