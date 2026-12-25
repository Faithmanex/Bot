"""Multi-Timeframe Trend Breakout (MTF_TrendBreakout).

Strictly causal rules (zero lookahead):
  1. HTF1 (default H4): Closed-candle Dual-EMA trend bias.
  2. HTF2 (default D1, optional): Closed-candle macro Dual-EMA alignment.
  3. Consolidation guard: LTF Choppiness Index CHOP(14) < chop_max.
  4. Trigger: Fresh LTF Close breakout beyond prior ``lookback``-bar High/Low.
  5. Optional causal quality guards (all ``0`` / off by default):
       - ``structure_lookback``:   Require Close beyond prior N-bar H/L (e.g. 50)
       - ``max_bar_atr``:          Skip exhaustion breakout bars wider than N * ATR
       - ``max_breakout_pen_atr``: Skip chased closes > N * ATR beyond breakout level
       - ``min_trend_bars_frac``:  Min fraction of prior 20 bars on trend side of EMA(20)
       - ``min_liq_room_atr``:     Min ATR distance to nearest unmitigated opposing swing wall
                                   (e.g. 5.0 = clear room; 999.0 = pure blue sky / no wall)
       - ``avoid_eq_ahead``:       1 = skip when an equal-highs/lows pool sits ahead of entry
  6. Stop-loss mode (``sl_mode``):
       - ``atr``      (default): ``Entry -/+ sl_atr * ATR(14)``
       - ``swing``:              Last confirmed causal fractal swing low/high + buffer
       - ``donchian``:           Opposite Donchian channel band + buffer
     Clamped to ``[min_sl_atr, max_sl_atr] * ATR(14)`` for safe position sizing.
  7. Execution: Market entry at next bar Open (``o[i + 1]``). Pair with Close-only ``trail_1r``.
"""
import numpy as np
import pandas as pd

from currency.unified_trading import _compute_consolidation_mask
from currency.modules.limit_confirmation import _swings
from currency.modules.strategy_utils import (
    calc_atr,
    calc_ema,
    causal_htf_ema_bias,
    compute_sl_distance,
    empty_signals_df,
    finalize_signals_df,
)

DEFAULTS = dict(
    lookback=15,
    structure_lookback=0,      # 0 = off; e.g. 50 requires breaking prior 50-bar H/L
    max_bar_atr=0.0,           # 0 = off; e.g. 1.5 skips climax spike candles
    max_breakout_pen_atr=0.0,  # 0 = off; e.g. 0.45 skips chased breakouts
    min_trend_bars_frac=0.0,   # 0 = off; e.g. 0.75 requires EMA20 trend persistence
    min_liq_room_atr=0.0,      # 0 = off; min ATR to opposing unmitigated swing wall
    liq_wing=3,                # fractal wing for confirmed causal liquidity swings
    liq_lookback=250,          # max bars back to track unmitigated opposing swings
    avoid_eq_ahead=0,          # 1 = skip if EQH/EQL pool lies ahead within liq_lookback
    sl_atr=1.8,
    sl_mode="atr",             # "atr" | "swing" | "donchian"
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
    struct_lb = max(0, int(round(p.get("structure_lookback", 0) or 0)))
    max_bar_atr = max(0.0, float(p.get("max_bar_atr", 0.0) or 0.0))
    max_pen_atr = max(0.0, float(p.get("max_breakout_pen_atr", 0.0) or 0.0))
    min_trend_frac = max(0.0, min(1.0, float(p.get("min_trend_bars_frac", 0.0) or 0.0)))
    min_liq_room = max(0.0, float(p.get("min_liq_room_atr", 0.0) or 0.0))
    liq_wing = max(1, int(round(p.get("liq_wing", 3) or 3)))
    liq_lb = max(20, int(round(p.get("liq_lookback", 250) or 250)))
    avoid_eq = int(round(float(p.get("avoid_eq_ahead", 0) or 0))) >= 1
    sl_atr = max(0.5, float(p["sl_atr"]))
    sl_mode = str(p.get("sl_mode", "atr") or "atr").strip().lower()
    swing_wing = max(1, int(round(p.get("swing_wing", 2))))
    sl_buffer_atr = max(0.0, float(p.get("sl_buffer_atr", 0.15)))
    min_sl_atr = max(0.1, float(p.get("min_sl_atr", 0.5)))
    max_sl_atr = max(min_sl_atr, float(p.get("max_sl_atr", 5.0)))
    chop_max = float(p["chop_max"])
    rr_val = float(rr) if rr is not None and float(rr) > 0 else 5.0
    min_gap = max(1, int(round(p.get("min_bars_between", 4))))

    if df is None or len(df) < max(65, lb + 5, struct_lb + 5):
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
    s_rhi = pd.Series(h).shift(1).rolling(struct_lb).max().to_numpy(dtype=float) if struct_lb > 0 else None
    s_rlo = pd.Series(l).shift(1).rolling(struct_lb).min().to_numpy(dtype=float) if struct_lb > 0 else None
    if min_trend_frac > 0:
        ema20 = calc_ema(c, 20)
        above_frac = pd.Series((c > ema20).astype(float)).rolling(20).mean().to_numpy(dtype=float)
        below_frac = pd.Series((c < ema20).astype(float)).rolling(20).mean().to_numpy(dtype=float)
    else:
        above_frac = below_frac = None

    swings = _swings(df, wing=swing_wing) if sl_mode == "swing" else []
    sw_ptr = 0
    last_sw_low = None
    last_sw_high = None

    use_liq = (min_liq_room > 0.0) or avoid_eq
    liq_swings = _swings(df, wing=liq_wing) if use_liq else []
    lq_ptr = 0
    active_liq_h = []
    active_liq_l = []

    trades = []
    last_sig_bar = -min_gap - 1
    start_bar = max(55, lb + 2, (struct_lb + 2) if struct_lb > 0 else 0)
    for i in range(start_bar, len(df) - 1):
        if sl_mode == "swing":
            while sw_ptr < len(swings) and swings[sw_ptr][0] <= i:
                _, sw_price, sw_kind = swings[sw_ptr]
                if sw_kind == "L":
                    last_sw_low = float(sw_price)
                else:
                    last_sw_high = float(sw_price)
                sw_ptr += 1

        if use_liq:
            while lq_ptr < len(liq_swings) and liq_swings[lq_ptr][0] <= i:
                conf_idx, sw_price, sw_kind = liq_swings[lq_ptr]
                sw_bar = conf_idx - liq_wing
                if sw_kind == "H":
                    active_liq_h.append((sw_bar, float(sw_price)))
                else:
                    active_liq_l.append((sw_bar, float(sw_price)))
                lq_ptr += 1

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

        # Optional strictly causal quality guards (all disabled when 0)
        if max_bar_atr > 0 and ((h[i] - l[i]) / ai) > max_bar_atr:
            continue
        if max_pen_atr > 0:
            pen = ((c[i] - rhi[i]) / ai) if bull_break else ((rlo[i] - c[i]) / ai)
            if pen > max_pen_atr:
                continue
        if struct_lb > 0:
            if bull_break and (not np.isfinite(s_rhi[i]) or c[i] <= s_rhi[i]):
                continue
            if bear_break and (not np.isfinite(s_rlo[i]) or c[i] >= s_rlo[i]):
                continue
        if min_trend_frac > 0:
            frac = above_frac[i] if bull_break else below_frac[i]
            if not np.isfinite(frac) or frac < min_trend_frac:
                continue

        is_buy = bull_break
        entry = float(o[i + 1])

        if use_liq:
            cutoff = i - liq_lb
            if is_buy:
                active_liq_h = [(b, px) for (b, px) in active_liq_h if b >= cutoff]
                ahead = [px for (_, px) in active_liq_h if px > entry]
            else:
                active_liq_l = [(b, px) for (b, px) in active_liq_l if b >= cutoff]
                ahead = [px for (_, px) in active_liq_l if px < entry]
            if min_liq_room > 0.0 and ahead:
                nearest_dist = ((min(ahead) - entry) if is_buy else (entry - max(ahead))) / ai
                if nearest_dist < min_liq_room:
                    continue
            if avoid_eq and len(ahead) >= 2:
                eq_tol = 0.4 * ai
                sa = sorted(ahead)
                if any((sa[k + 1] - sa[k]) <= eq_tol for k in range(len(sa) - 1)):
                    continue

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
