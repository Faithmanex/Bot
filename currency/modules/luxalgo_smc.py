"""
LuxAlgo "Smart Money Concepts" port (pandas).

This is the LuxAlgo half of `LuxAlgo_SMC_PDF_Strategies.pine`, kept separate
from `smc_core.py` (which implements the three PDF strategy sets). It mirrors
the indicator's causal logic:

* swing / internal market structure from `leg(size)` pivots
  - swing structure  : `swings_length` (default 50)
  - internal structure: `internal_length` (default 5)
* BOS / CHoCH labelling: a close through the last unconsumed confirmed pivot
  is a CHoCH when the current structure bias is opposite, else a BOS.
* order blocks: the extreme parsed high/low between the broken pivot and the
  break bar. On a "high volatility" bar ((high-low) >= 2 * volatility) the
  wick is excluded from the block (`parsedHigh = low`, `parsedLow = high`),
  exactly like the Pine script. Blocks can be filtered by ATR(200) or by the
  cumulative mean range.
* equal highs / lows, fair value gaps (3-bar imbalance) and the premium /
  discount dealing range, all as of the current closed bar.

Everything here is dataframe based and has no MT5 dependency. The public
entry point is `find_luxalgo_smc`, which returns the bot's trade dicts
(Occurence / Entry / Stop_Loss / Take_Profit / Risk_to_Reward_Ratio), where
`Occurence` is an index label of the source dataframe.

Causality / repainting
----------------------
Pivots are only published `length` bars after the pivot bar (that is how
`leg(size)` works), and liquidity pools used for take profit are restricted
to pivots confirmed at or before the event bar. Nothing in this module reads
a future bar, so backtest and live see the same signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .smc_core import trades_to_plot_df

# ------------------------------------------------------------------ defaults

DEFAULT_PARAMS = {
    # structure
    "swings_length": 50,
    "internal_length": 5,
    "use_swing": True,
    "use_internal": False,
    "allow_bos": True,
    "allow_choch": True,
    "min_leg_units": 1.0,
    # order blocks
    "ob_filter": "atr",           # "atr" | "range"
    "lux_ob_retrace_level": 0.5,  # 0 = zone edge near price, 1 = far edge
    "sl_buffer_fib": 0.272,       # stop beyond the block (bot convention)
    "min_sl_units": 1.0,          # minimum risk in trade units ("pips")
    # entries
    "entry_mode": "retest",       # "retest" (limit in the block) | "breakout"
    # confluence (off by default so results are comparable to the PDF set)
    "require_fvg": False,
    "require_pd": False,
    # equal highs/lows
    "eq_enabled": True,
    "eq_threshold": 0.1,          # fraction of ATR, Pine default
}


# ------------------------------------------------------------------- helpers

def params_for(symbol, timeframe=None, defaults=None):
    """Merge the per-symbol `strategy_params` from settings over defaults.

    Only keys that exist in the defaults are kept, so a symbol tuned for
    another strategy (Structure2, Noir, ...) cannot leak unrelated values.
    """
    base = dict(DEFAULT_PARAMS if defaults is None else defaults)
    sp = {}
    try:
        from ..settings import load_settings
        cfg = load_settings()
        key = f"{symbol}_{timeframe}" if (symbol and timeframe) else symbol
        if key and key in cfg:
            sp = cfg[key].get("strategy_params", {})
        elif symbol and symbol in cfg:
            sp = cfg[symbol].get("strategy_params", {})
    except Exception:
        pass
    return {**base, **{k: v for k, v in sp.items() if k in base}}


def _ohlc(df):
    return (df["Open"].to_numpy(dtype=float),
            df["High"].to_numpy(dtype=float),
            df["Low"].to_numpy(dtype=float),
            df["Close"].to_numpy(dtype=float))


def true_range(high, low, close):
    """Pine `ta.tr` (true range), first bar uses high-low."""
    prev_close = np.empty_like(close)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_close),
                               np.abs(low - prev_close)))
    tr[0] = high[0] - low[0]
    return tr


def volatility_series(high, low, close, kind="atr", length=200):
    """Pine `ta.atr(200)` or `ta.cum(ta.tr)/bar_index`."""
    tr = true_range(high, low, close)
    if kind == "range":
        return np.cumsum(tr) / np.arange(1, len(tr) + 1, dtype=float)
    # RMA / Wilder smoothing == ewm(alpha=1/length) seeded on the first bar
    return pd.Series(tr).ewm(alpha=1.0 / max(int(length), 1),
                             adjust=False).mean().to_numpy()


def indicator_state(df, params=None):
    """Shared per-bar arrays used by the structure and block detectors."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    o, h, l, c = _ohlc(df)
    vol = volatility_series(h, l, c, kind=str(p.get("ob_filter", "atr")))
    high_vol = (h - l) >= 2.0 * vol
    parsed_high = np.where(high_vol, l, h)
    parsed_low = np.where(high_vol, h, l)
    return {
        "open": o, "high": h, "low": l, "close": c,
        "atr": volatility_series(h, l, c, kind="atr"),
        "vol": vol, "high_vol": high_vol,
        "parsed_high": parsed_high, "parsed_low": parsed_low,
    }


# ------------------------------------------------------------------ structure

def swing_pivots(high, low, length):
    """Confirmed pivots from Pine's `leg(size)` state machine.

    `leg()` flips to bullish when `low[size] < ta.lowest(size)` and to
    bearish when `high[size] > ta.highest(size)`; a pivot is only published
    when the leg *changes* (so legs strictly alternate). The pivot bar is
    `i - length`, the confirmation bar is `i`, i.e. `confirm == pos + length`.

    Returns chronologically ordered dicts:
    {pos, confirm, price, kind: "high"|"low"}.
    """
    length = max(int(length), 1)
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    n = len(high)
    out = []
    if n <= length:
        return out

    hw = np.lib.stride_tricks.sliding_window_view(high, length + 1)
    lw = np.lib.stride_tricks.sliding_window_view(low, length + 1)
    new_leg_high = hw[:, 0] > hw[:, 1:].max(axis=1)
    new_leg_low = lw[:, 0] < lw[:, 1:].min(axis=1)

    leg = 0  # BEARISH_LEG in the Pine script
    for j in range(len(new_leg_high)):
        if new_leg_high[j]:
            new_leg = 0
        elif new_leg_low[j]:
            new_leg = 1
        else:
            continue
        if new_leg == leg:
            continue                     # ta.change(leg) == 0
        leg = new_leg
        i = j + length
        if leg == 1:
            out.append({"pos": int(j), "confirm": int(i),
                        "price": float(low[j]), "kind": "low"})
        else:
            out.append({"pos": int(j), "confirm": int(i),
                        "price": float(high[j]), "kind": "high"})
    return out


def structure_events(df, pivots):
    """BOS / CHoCH events for one structure (swing or internal).

    Pine semantics: the last confirmed, unconsumed pivot of a side is broken
    by a *crossover* of the close (`close[i] > level and close[i-1] <= level`),
    which avoids firing on data that was already through the level while the
    pivot was still unconfirmed. Each side is consumed once.
    """
    _, high, low, close = _ohlc(df)
    index = df.index
    n = len(close)
    highs = [p for p in pivots if p["kind"] == "high"]
    lows = [p for p in pivots if p["kind"] == "low"]
    events = []
    bias = 0
    hi_q = lo_q = 0
    pend_hi = pend_lo = None

    for i in range(n):
        while hi_q < len(highs) and highs[hi_q]["confirm"] <= i:
            pend_hi = highs[hi_q]
            hi_q += 1
        while lo_q < len(lows) and lows[lo_q]["confirm"] <= i:
            pend_lo = lows[lo_q]
            lo_q += 1

        prev_close = close[i - 1] if i > 0 else close[i]

        if (pend_hi is not None and close[i] > pend_hi["price"]
                and prev_close <= pend_hi["price"]):
            tag = "CHoCH" if bias == -1 else "BOS"
            events.append({
                "dir": 1, "pos": i, "time": index[i], "tag": tag,
                "bias_before": bias, "pivot_pos": pend_hi["pos"],
                "broken": float(pend_hi["price"]),
                "origin": float(low[pend_hi["pos"]:i + 1].min()),
                "source": "swing",
            })
            bias = 1
            pend_hi = None

        if (pend_lo is not None and close[i] < pend_lo["price"]
                and prev_close >= pend_lo["price"]):
            tag = "CHoCH" if bias == 1 else "BOS"
            events.append({
                "dir": -1, "pos": i, "time": index[i], "tag": tag,
                "bias_before": bias, "pivot_pos": pend_lo["pos"],
                "broken": float(pend_lo["price"]),
                "origin": float(high[pend_lo["pos"]:i + 1].max()),
                "source": "swing",
            })
            bias = -1
            pend_lo = None

    return events


def order_block_for_event(parsed_high, parsed_low, pivot_pos, event_pos,
                          direction):
    """Order block created by a structure break.

    Pine `storeOrdeBlock`: the extreme parsed low (bullish break) or parsed
    high (bearish break) between the broken pivot and the break bar. The break
    bar itself is excluded (Pine slices up to `bar_index`).
    """
    start = max(int(pivot_pos), 0)
    end = max(int(event_pos), start + 1)
    if direction == 1:
        seg = parsed_low[start:end]
    else:
        seg = parsed_high[start:end]
    if seg.size == 0:
        start = min(max(int(event_pos), 0), len(parsed_high) - 1)
        seg = (parsed_low if direction == 1 else parsed_high)[start:start + 1]
    if seg.size == 0:
        return None
    pos = start + int(np.argmin(seg) if direction == 1 else np.argmax(seg))
    top = float(parsed_high[pos])
    bottom = float(parsed_low[pos])
    if top < bottom:
        top, bottom = bottom, top
    return {"top": top, "bottom": bottom, "pos": int(pos),
            "time": None, "bias": int(direction)}


# ------------------------------------------------------------ equal highs/lows

def equal_highs_lows(pivots, atr, threshold=0.1):
    """Consecutive same-side pivots within `threshold * ATR` are EQH/EQL."""
    out = []
    n = len(atr)
    for kind, tag in (("high", "EQH"), ("low", "EQL")):
        prev = None
        for p in [x for x in pivots if x["kind"] == kind]:
            if prev is not None:
                a = min(int(p["confirm"]), n - 1)
                level = float(atr[a]) if n else 0.0
                if level > 0 and abs(p["price"] - prev["price"]) < threshold * level:
                    out.append({"kind": tag, "price": float(p["price"]),
                                "pos": int(p["confirm"]), "a": prev["pos"],
                                "b": p["pos"]})
            prev = p
    return out


# ------------------------------------------------------------------ fair value gaps

def fair_value_gaps(df, params=None):
    """Three-bar imbalances with LuxAlgo's mitigation rule.

    On the chart timeframe (the default) Pine's auto threshold is zero, so a
    gap is a strict 3-bar imbalance: `low > high[2]` (bullish, previous bar
    bullish) or `high < low[2]` (bearish, previous bar bearish). A gap is
    mitigated when price trades back through its far edge.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    _, h, l, c = _ohlc(df)
    o = df["Open"].to_numpy(dtype=float)
    n = len(c)
    fvgs = []
    active_bull = []
    active_bear = []

    def _sweep(active, idx, breached):
        still = []
        for f in active:
            if breached(f):
                f["mitigated"] = idx
            else:
                still.append(f)
        return still

    for i in range(2, n):
        active_bull = _sweep(active_bull, i, lambda f: l[i] < f["bottom"])
        active_bear = _sweep(active_bear, i, lambda f: h[i] > f["top"])

        last_close, last_open = c[i - 1], o[i - 1]
        last2_high, last2_low = h[i - 2], l[i - 2]

        if (l[i] > last2_high and last_close > last2_high
                and last_close > last_open):
            f = {"bias": 1, "top": float(l[i]), "bottom": float(last2_high),
                 "formed": i, "mitigated": None}
            fvgs.append(f)
            active_bull.append(f)
        if (h[i] < last2_low and last_close < last2_low
                and last_close < last_open):
            f = {"bias": -1, "top": float(last2_low), "bottom": float(h[i]),
                 "formed": i, "mitigated": None}
            fvgs.append(f)
            active_bear.append(f)

    return fvgs


def active_fvgs(fvgs, pos, bias):
    """Gaps of `bias` formed at or before `pos` and not yet mitigated."""
    return [f for f in fvgs
            if f["bias"] == bias and f["formed"] <= pos
            and (f["mitigated"] is None or f["mitigated"] > pos)]


# -------------------------------------------------------- liquidity & dealing range

def liquidity_pools(pivots, eq_levels, pos):
    """BSL / SSL pools known at `pos` (only confirmed pivots / EQ levels)."""
    pools = []
    for p in pivots:
        if p["confirm"] <= pos:
            pools.append((float(p["price"]),
                          "BSL" if p["kind"] == "high" else "SSL"))
    for e in eq_levels:
        if e["pos"] <= pos:
            pools.append((float(e["price"]),
                          "BSL" if e["kind"] == "EQH" else "SSL"))
    return pools


def premium_discount(pivots, pos):
    """Dealing range (last confirmed swing high/low) and its 0.5 equilibrium."""
    hs = [p for p in pivots if p["kind"] == "high" and p["confirm"] <= pos]
    ls = [p for p in pivots if p["kind"] == "low" and p["confirm"] <= pos]
    if not hs or not ls:
        return None
    rh, rl = hs[-1]["price"], ls[-1]["price"]
    if rh <= rl:
        return None
    return {"rh": rh, "rl": rl, "eq": (rh + rl) / 2.0}


def _pick_tp(entry, sl, direction, pools, RR):
    """Nearest opposing pool paying at least 1R, else the RR multiple."""
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    if direction == 1:
        cands = [p for p, k in pools if k == "BSL" and p >= entry + risk]
        if cands:
            return min(cands)
        return entry + risk * RR
    cands = [p for p, k in pools if k == "SSL" and p <= entry - risk]
    if cands:
        return max(cands)
    return entry - risk * RR


# ---------------------------------------------------------------- entry point

def find_luxalgo_smc(df, pip, RR, params=None):
    """Generate trade dicts from LuxAlgo SMC structure, blocks and gaps.

    Entry models
    ------------
    retest  : limit order inside the order block created by the break
              (`lux_ob_retrace_level`: 0 = near edge, 0.5 = block mean, 1 =
              far edge). The backtester fills it when price returns.
    breakout: market entry at the close of the break bar.

    Risk
    ----
    Stop beyond the block by `sl_buffer_fib` of its height, with at least
    `min_sl_units` trade units of risk. Target is the nearest opposing
    liquidity pool paying >= 1R, otherwise `RR` times the risk.
    """
    if df is None or len(df) < 10:
        return []

    p = {**DEFAULT_PARAMS, **(params or {})}
    try:
        pip = float(pip)
    except (TypeError, ValueError):
        pip = 0.0
    if not np.isfinite(pip) or pip <= 0:
        rng = (df["High"] - df["Low"]).median()
        pip = float(rng) if rng and np.isfinite(rng) and rng > 0 else 1e-4

    st = indicator_state(df, p)
    h, l, c = st["high"], st["low"], st["close"]
    n = len(c)

    structures = []
    all_pivots = []
    if bool(p.get("use_swing", True)):
        piv = swing_pivots(h, l, int(p["swings_length"]))
        all_pivots.extend(piv)
        structures.append((structure_events(df, piv), 2))
    if bool(p.get("use_internal", False)):
        piv_i = swing_pivots(h, l, int(p["internal_length"]))
        all_pivots.extend(piv_i)
        structures.append((structure_events(df, piv_i), 1))
    if not structures:
        return []

    # keep pivot list chronological for range/pool lookups
    all_pivots.sort(key=lambda x: x["confirm"])

    eq_levels = (equal_highs_lows(all_pivots, st["atr"],
                                  float(p["eq_threshold"]))
                 if bool(p.get("eq_enabled", True)) else [])
    fvgs = fair_value_gaps(df, p)

    warmup = int(p.get("swings_length", 50)) + 2
    if str(p.get("ob_filter", "atr")) == "atr":
        warmup = max(warmup, 200)

    by_occ = {}
    for events, priority in structures:
        for ev in events:
            i = int(ev["pos"])
            if i < warmup or i >= n:
                continue
            if ev["tag"] == "BOS" and not bool(p.get("allow_bos", True)):
                continue
            if ev["tag"] == "CHoCH" and not bool(p.get("allow_choch", True)):
                continue
            if abs(ev["broken"] - ev["origin"]) < float(p["min_leg_units"]) * pip:
                continue

            ob = order_block_for_event(st["parsed_high"], st["parsed_low"],
                                       ev["pivot_pos"], i, ev["dir"])
            if ob is None:
                continue
            top, bottom = ob["top"], ob["bottom"]
            size = max(top - bottom, pip)
            dir_ = int(ev["dir"])
            close_i = float(c[i])

            if str(p.get("entry_mode", "retest")) == "breakout":
                entry = close_i
                if dir_ == 1 and entry <= bottom:
                    continue
                if dir_ == -1 and entry >= top:
                    continue
            else:
                r = min(max(float(p.get("lux_ob_retrace_level", 0.5)), 0.0), 1.0)
                if dir_ == 1:
                    entry = top - r * size
                    if entry >= close_i:
                        continue
                else:
                    entry = bottom + r * size
                    if entry <= close_i:
                        continue

            # optional confluence filters
            if bool(p.get("require_pd", False)):
                rng = premium_discount(all_pivots, i)
                if rng is None:
                    continue
                if dir_ == 1 and entry > rng["eq"]:
                    continue
                if dir_ == -1 and entry < rng["eq"]:
                    continue

            if bool(p.get("require_fvg", False)):
                zone_lo, zone_hi = bottom, top
                if not any(f["bottom"] <= zone_hi and f["top"] >= zone_lo
                           for f in active_fvgs(fvgs, i, dir_)):
                    continue

            min_sl = float(p.get("min_sl_units", 1.0)) * pip
            buf = float(p.get("sl_buffer_fib", 0.272)) * size
            if dir_ == 1:
                sl = min(bottom - buf, entry - min_sl)
                risk = entry - sl
                if risk <= 0:
                    continue
                tp = _pick_tp(entry, sl, 1,
                              liquidity_pools(all_pivots, eq_levels, i), RR)
                if tp is None or tp <= entry:
                    continue
            else:
                sl = max(top + buf, entry + min_sl)
                risk = sl - entry
                if risk <= 0:
                    continue
                tp = _pick_tp(entry, sl, -1,
                              liquidity_pools(all_pivots, eq_levels, i), RR)
                if tp is None or tp >= entry:
                    continue

            trade = {
                "Occurence": ev["time"],
                "Entry": float(entry),
                "Stop_Loss": float(sl),
                "Take_Profit": float(tp),
                "Risk_to_Reward_Ratio": abs(tp - entry) / risk,
                "_source": int(priority),
                "_tag": ev["tag"],
                "_dir": dir_,
                "_broken": float(ev["broken"]),
                "_origin": float(ev["origin"]),
                "_ob_top": float(top),
                "_ob_bottom": float(bottom),
            }
            cur = by_occ.get(trade["Occurence"])
            if cur is None or trade["_source"] > cur["_source"]:
                by_occ[trade["Occurence"]] = trade

    out = sorted(by_occ.values(), key=lambda t: t["Occurence"])
    return out


def structure_frame(df, params=None):
    """Debug / chart helper: flat list of structure events and blocks.

    Not used by the strategy, but useful for tests and for a future web chart
    overlay (BOS/CHoCH lines, order block boxes, FVG boxes, EQH/EQL).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    st = indicator_state(df, p)
    h, l = st["high"], st["low"]
    piv = swing_pivots(h, l, int(p["swings_length"]))
    events = structure_events(df, piv)
    rows = []
    for ev in events:
        ob = order_block_for_event(st["parsed_high"], st["parsed_low"],
                                   ev["pivot_pos"], ev["pos"], ev["dir"])
        rows.append({**ev, "ob": ob})
    return {"events": rows,
            "pivots": piv,
            "fvgs": fair_value_gaps(df, p),
            "eq": equal_highs_lows(piv, st["atr"], float(p["eq_threshold"]))}
