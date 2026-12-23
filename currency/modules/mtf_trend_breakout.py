"""Multi-Timeframe Trend Breakout (MTF_TrendBreakout).

Strictly causal rules (zero lookahead):
  1. HTF1 (default H4): Closed-candle Dual-EMA trend bias.
  2. HTF2 (default D1, optional): Closed-candle macro Dual-EMA alignment.
  3. Consolidation guard: LTF Choppiness Index CHOP(14) < chop_max.
  4. Trigger: Fresh LTF Close breakout beyond prior ``lookback``-bar High/Low.
  5. Stop-loss mode (``sl_mode``):
       - ``atr``      (default): ``Entry -/+ sl_atr * ATR(14)``
       - ``swing``:              Last confirmed causal fractal swing low/high + buffer
       - ``donchian``:           Opposite Donchian channel band + buffer
     Clamped to ``[min_sl_atr, max_sl_atr] * ATR(14)`` for safe position sizing.
  6. Execution: Market entry at next bar Open (``o[i + 1]``). Pair with Close-only ``trail_1r``.
"""
import numpy as np
import pandas as pd

from currency.unified_trading import _compute_consolidation_mask
from currency.modules.limit_confirmation import _swings
from currency.modules.strategy_utils import (
    calc_atr,
    causal_htf_ema_bias,
    compute_sl_distance,
    empty_signals_df,
    finalize_signals_df,
)

DEFAULTS = dict(
    lookback=15,
    sl_atr=1.8,
    sl_mode="atr",         # "atr" | "swing" | "donchian"
    swing_wing=2,
    sl_buffer_atr=0.15,
    min_sl_atr=0.5,
    max_sl_atr=5.0,
    chop_max=60.0,
    htf1="H4",
    htf2="D1",
    htf1_fast=20,
    htf1_slow=50,
    htf2_fast=10,
    htf2_slow=30,
    min_bars_between=4,
)


def find_signals(df, rr=5.0, symbol=None, **params):
    """Find strictly causal Multi-Timeframe Trend Breakout setups."""
    p = {**DEFAULTS, **params}
    lb = max(5, int(round(p["lookback"])))
    sl_atr = max(0.5, float(p["sl_atr"]))
    sl_mode = str(p.get("sl_mode", "atr") or "atr").strip().lower()
    swing_wing = max(1, int(round(p.get("swing_wing", 2))))
    sl_buffer_atr = max(0.0, float(p.get("sl_buffer_atr", 0.15)))
    min_sl_atr = max(0.1, float(p.get("min_sl_atr", 0.5)))
    max_sl_atr = max(min_sl_atr, float(p.get("max_sl_atr", 5.0)))
    chop_max = float(p["chop_max"])
    rr_val = float(rr) if rr is not None and float(rr) > 0 else 5.0
    min_gap = max(1, int(round(p.get("min_bars_between", 4))))

    if df is None or len(df) < max(65, lb + 5):
        return empty_signals_df()

    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("Open", "High", "Low", "Close"))
    idx = df.index
    atr = calc_atr(h, l, c, period=14)
    b1 = causal_htf_ema_bias(df, symbol, p["htf1"], p["htf1_fast"], p["htf1_slow"])
    htf2 = p.get("htf2")
    use_htf2 = bool(htf2) and str(htf2).lower() != "off"
    b2 = causal_htf_ema_bias(df, symbol, htf2, p["htf2_fast"], p["htf2_slow"]) if use_htf2 else None
    chop_bad = _compute_consolidation_mask(df, period=14, max_chop=chop_max) if chop_max > 0 else None

    rhi = pd.Series(h).shift(1).rolling(lb).max().to_numpy(dtype=float)
    rlo = pd.Series(l).shift(1).rolling(lb).min().to_numpy(dtype=float)

    swings = _swings(df, wing=swing_wing) if sl_mode == "swing" else []
    sw_ptr = 0
    last_sw_low = None
    last_sw_high = None

    trades = []
    last_sig_bar = -min_gap - 1
    for i in range(max(55, lb + 2), len(df) - 1):
        if sl_mode == "swing":
            while sw_ptr < len(swings) and swings[sw_ptr][0] <= i:
                _, sw_price, sw_kind = swings[sw_ptr]
                if sw_kind == "L":
                    last_sw_low = float(sw_price)
                else:
                    last_sw_high = float(sw_price)
                sw_ptr += 1

        if i - last_sig_bar < min_gap:
            continue
        ai = atr[i]
        if not np.isfinite(ai) or ai <= 0:
            continue
        if chop_bad is not None and chop_bad[i]:
            continue
        bias = b1[i]
        if bias == 0 or (b2 is not None and b2[i] != bias):
            continue

        bull_break = bias == 1 and c[i] > rhi[i] and c[i - 1] <= rhi[i - 1]
        bear_break = bias == -1 and c[i] < rlo[i] and c[i - 1] >= rlo[i - 1]
        if not (bull_break or bear_break):
            continue

        is_buy = bull_break
        entry = float(o[i + 1])
        dist = compute_sl_distance(
            is_buy=is_buy,
            entry=entry,
            atr_val=ai,
            sl_mode=sl_mode,
            sl_atr=sl_atr,
            swing_low=last_sw_low,
            swing_high=last_sw_high,
            band_low=rlo[i],
            band_high=rhi[i],
            sl_buffer_atr=sl_buffer_atr,
            min_sl_atr=min_sl_atr,
            max_sl_atr=max_sl_atr,
        )
        sl = float(entry - dist) if is_buy else float(entry + dist)
        tp = float(entry + dist * rr_val) if is_buy else float(entry - dist * rr_val)
        trades.append({
            "Occurence": idx[i + 1],
            "Entry": entry,
            "Stop_Loss": sl,
            "Take_Profit": tp,
            "Risk_to_Reward_Ratio": rr_val,
        })
        last_sig_bar = i

    return finalize_signals_df(trades)
