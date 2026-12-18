"""BOS+CHoCH trend-continuation: partial/BE accounting tests."""
import pandas as pd

from currency.modules.bos_choch_trend import simulate_partial


def _df(rows):
    idx = pd.date_range("2026-01-01", periods=len(rows), freq="1min")
    return pd.DataFrame(rows, index=idx,
                        columns=["Open", "High", "Low", "Close"])


def _trade(direction="SELL", entry=100.0, sl=110.0):
    return pd.DataFrame([{
        "Direction": direction,
        "EntryTime": pd.Timestamp("2026-01-01 00:00"),
        "Entry": entry, "Stop_Loss": sl,
        "Take_Profit": entry - 2 * abs(entry - sl),
        "BosTime": pd.Timestamp("2026-01-01"), "BosLevel": 105.0,
        "ChochTime": pd.Timestamp("2026-01-01"), "ChochLevel": 102.0,
        "PullbackExtreme": sl, "Risk_to_Reward_Ratio": 2.0}])


def test_sell_partial_then_tp_2r():
    # entry 100, SL 110, 1R=90, TP2R=80: +0.5R partial + 0.5*2R = 1.5R
    df = _df([(100, 101, 99, 100), (99, 99, 89, 90), (90, 95, 85, 86),
              (86, 87, 79, 80)])
    taken, s = simulate_partial(_trade(), df, rr=2.0)
    assert s["trades"] == 1 and taken.iloc[0].Result == "TP"
    assert taken.iloc[0].PnL_R == 1.5
    assert s["final_balance"] == 1037.5


def test_sell_partial_then_breakeven():
    df = _df([(100, 101, 99, 100), (99, 99, 89, 90), (90, 100.5, 88, 99)])
    taken, s = simulate_partial(_trade(), df, rr=3.0)
    assert taken.iloc[0].Result == "BE"
    assert taken.iloc[0].PnL_R == 0.5


def test_sell_sl_before_1r_full_loss():
    df = _df([(100, 101, 99, 100), (100, 111, 95, 105)])
    taken, s = simulate_partial(_trade(), df, rr=2.0)
    assert taken.iloc[0].Result == "SL"
    assert taken.iloc[0].PnL_R == -1.0
    assert s["final_balance"] == 975.0


def test_buy_partial_then_tp_3r():
    # entry 100, SL 90, 1R=110, TP3R=130: +0.5 + 0.5*3 = 2.0R
    df = _df([(100, 101, 99, 100), (101, 111, 100, 110),
              (110, 131, 105, 130)])
    taken, s = simulate_partial(
        _trade(direction="BUY", entry=100.0, sl=90.0), df, rr=3.0)
    assert taken.iloc[0].Result == "TP"
    assert taken.iloc[0].PnL_R == 2.0
