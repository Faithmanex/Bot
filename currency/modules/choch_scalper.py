"""Change of Character (CHoCH) Scalper strategy.

Uses the exact same causal CHoCH pullback-retest engine as
``ChochPullbackRetest`` (``currency.modules.choch_pullback_retest.find_signals``)
with faster, tighter scalp-oriented defaults and optimizable parameters.
"""
import numpy as np
import pandas as pd

from currency.modules.choch_pullback_retest import (
    find_signals as _choch_find_signals,
)

DEFAULTS = dict(
    wing=2,
    eqh_tol_atr=1.2,
    eqh_lookback_swings=3,
    close_tol_frac=0.20,
    min_leg_atr=0.30,
    expiry_bars=24,
    sl_buffer_atr=0.05,
    sl_anchor="prev",
    weak_lookback_bars=120,
    min_rr=0.0,
    allow_tight_sl=True,
)


def find_signals(df, rr=2.0, **params):
    """Find CHoCH scalper setups using ``choch_pullback_retest.find_signals``.

    Parameters
    ----------
    df : pandas.DataFrame
        OHLC DataFrame with DatetimeIndex and columns Open, High, Low, Close.
    rr : float
        If > 0, sets Take_Profit to Entry +/- |Entry - Stop_Loss| * rr;
        otherwise keeps the structural Weak Low/High target.
    **params :
        Overrides for DEFAULTS (wing, eqh_tol_atr, eqh_lookback_swings,
        close_tol_frac, min_leg_atr, expiry_bars, sl_buffer_atr, sl_anchor,
        weak_lookback_bars, min_rr).
    """
    p = {**DEFAULTS, **params}
    p["wing"] = max(1, int(round(p["wing"])))
    p["eqh_lookback_swings"] = max(1, int(round(p["eqh_lookback_swings"])))
    p["expiry_bars"] = max(2, int(round(p["expiry_bars"])))
    p["weak_lookback_bars"] = max(20, int(round(p["weak_lookback_bars"])))

    cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
            "Risk_to_Reward_Ratio"]
    if df is None or len(df) < max(25, 2 * p["wing"] + 5):
        return pd.DataFrame(columns=cols)

    trades = _choch_find_signals(df, **p)
    if not len(trades):
        return pd.DataFrame(columns=cols)

    out = trades.copy()
    if rr is not None and float(rr) > 0:
        rr_val = float(rr)
        risk = (out["Entry"] - out["Stop_Loss"]).abs()
        is_buy = out["Direction"].str.upper() == "BUY"
        out["Take_Profit"] = np.where(
            is_buy,
            out["Entry"] + risk * rr_val,
            out["Entry"] - risk * rr_val,
        )
        out["Risk_to_Reward_Ratio"] = rr_val

    out = out.rename(columns={"EntryTime": "Occurence"})
    out.sort_values("Occurence", inplace=True)
    return out[cols].reset_index(drop=True)
