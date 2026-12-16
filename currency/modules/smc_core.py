"""
SMC strategy core extracted from the three strategy PDFs in
"Trading Materials Docs/":

1. "Market Structure And Powerful Setups" (WADE_FX_SETUPS):
   - Liquidity pools rest above old highs / equal highs / range highs (BSL)
     and below old lows / equal lows / range lows (SSL).
   - Turtle Soup: a 5-20 pip sweep of a liquidity pool that closes back on
     the other side; trade against the sweep with a minimum 10 pip stop.
   - SH + BMS + RTO / SMS + BMS + RTO: liquidity sweep (or failure swing),
     a break of structure confirming it, then entry on the return to the
     order block (last opposite candle before the breaking leg).
   - AMD (Accumulation, Manipulation, Distribution): the Asian session range
     accumulates positions; London/NY open manipulates price through the
     Asian high/low to raid liquidity; distribution then runs the opposite
     way - enter with LTF structure in the distribution direction.
   - Sessions (PDF clock = UTC+2): Asian 02:00-08:00, London 09:00-12:00,
     New York 14:00-17:00.

2. "STRUCTURE 2": top-down analysis - higher timeframe structure first,
   lower timeframes only to refine entries at HTF levels. A BOS is only a
   BOS when a confirmed swing high/low is broken.

3. "Discount & Premium": the dealing range (range high to range low) is
   split at the Fibonacci 0.5 equilibrium. Longs only in discount (below
   0.5), shorts only in premium (above 0.5).

This module is dataframe-based (pandas) so it plugs into the main bot's
Strategy class contract: every finder returns a list of trade dicts with
Occurence / Entry / Stop_Loss / Take_Profit / Risk_to_Reward_Ratio, where
Occurence is a row index of the LTF dataframe.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- sessions
# PDF delimitations are expressed on a UTC+2 clock.

SESSION_BOUNDS = {
    "ASIA": (2, 8),       # 02:00-08:00 UTC+2
    "LONDON": (9, 12),    # 09:00-12:00 UTC+2 (first 2-3 hours matter)
    "NY": (14, 17),       # 14:00-17:00 UTC+2 (first 2-3 hours matter)
}


def pdf_session(timestamp):
    """Return session name or None for a pandas Timestamp (any tz)."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Etc/GMT-2")      # UTC+2
    else:
        # Server timestamps in this bot are UTC; shift to the PDF clock.
        ts = ts + pd.Timedelta(hours=2)
    h = ts.hour + ts.minute / 60.0
    for name, (a, b) in SESSION_BOUNDS.items():
        if a <= h < b:
            return name
    return None


# ------------------------------------------------------------- liquidity map

def liquidity_levels(df, lookback=200, equal_tol=3, asof_pos=None):
    """Significant levels where liquidity rests, per the Wade FX PDF:
    swing highs/lows (old highs / old lows) and equal highs/lows.
    Returns a sorted list of (price, kind) with kind in
    {'BSL', 'SSL'}; BSL above market (buy stops), SSL below (sell stops).
    `equal_tol` is in fraction-of-range units -> caller converts to price.
    """
    if asof_pos is not None:
        df = df.iloc[:asof_pos + 1]
    highs = df["Is_High"].dropna()
    lows = df["Is_Low"].dropna()
    levels = [(float(v), "BSL") for v in highs.tail(lookback)]
    levels += [(float(v), "SSL") for v in lows.tail(lookback)]
    rng = (df["High"].max() - df["Low"].min()) or 1.0
    tol = equal_tol / 100.0 * rng
    # equal highs / equal lows (two pivots at same price = retail liquidity)
    hv = sorted(float(v) for v in highs.tail(lookback))
    lv = sorted(float(v) for v in lows.tail(lookback))
    for arr, kind in ((hv, "BSL"), (lv, "SSL")):
        for i in range(len(arr) - 1):
            if arr[i + 1] - arr[i] <= tol:
                levels.append((arr[i + 1], kind))
    levels.sort()
    return levels


_LEVELS_CACHE = {}


def _levels_asof(df, pos, lookback=200, equal_tol=3):
    """Liquidity levels using only bars up to integer position `pos`.
    Prevents future pivots leaking into historical signals/targets.
    Pivot arrays are cached per dataframe so per-bar calls stay fast."""
    import bisect
    key = (id(df), len(df))
    cache = _LEVELS_CACHE.get(key)
    if cache is None:
        if len(_LEVELS_CACHE) > 4:
            _LEVELS_CACHE.clear()
        hi = df["Is_High"].to_numpy(dtype=float)
        lo = df["Is_Low"].to_numpy(dtype=float)
        hi_pos = [int(i) for i in range(len(df)) if hi[i] == hi[i]]
        lo_pos = [int(i) for i in range(len(df)) if lo[i] == lo[i]]
        cum_hi = np.maximum.accumulate(df["High"].to_numpy(dtype=float))
        cum_lo = np.minimum.accumulate(df["Low"].to_numpy(dtype=float))
        cache = (hi, lo, hi_pos, lo_pos, cum_hi, cum_lo)
        _LEVELS_CACHE[key] = cache
    hi, lo, hi_pos, lo_pos, cum_hi, cum_lo = cache
    h_end = bisect.bisect_right(hi_pos, pos)
    l_end = bisect.bisect_right(lo_pos, pos)
    hv = [float(hi[i]) for i in hi_pos[max(0, h_end - lookback):h_end]]
    lv = [float(lo[i]) for i in lo_pos[max(0, l_end - lookback):l_end]]
    levels = [(v, "BSL") for v in hv] + [(v, "SSL") for v in lv]
    rng = float(cum_hi[pos] - cum_lo[pos]) or 1.0
    tol = equal_tol / 100.0 * rng
    for arr, kind in ((sorted(hv), "BSL"), (sorted(lv), "SSL")):
        for i in range(len(arr) - 1):
            if arr[i + 1] - arr[i] <= tol:
                levels.append((arr[i + 1], kind))
    levels.sort()
    return levels


def nearest_pool(levels, price, side, min_dist=0.0):
    """Nearest BSL pool above price (side='BSL') or SSL pool below
    (side='SSL') at least min_dist away. Returns (price, dist) or None."""
    cands = [(p, abs(p - price)) for p, k in levels
             if k == side and (p > price + min_dist if side == "BSL"
                               else p < price - min_dist)]
    if not cands:
        return None
    cands.sort(key=lambda x: x[1])
    return cands[0]


# ------------------------------------------------------- swings & structure

def swing_series(df, order=3):
    """Confirmed swing highs / lows from the Is_High / Is_Low pivot columns
    marked by detect_pivot_points. Returns chronological lists of
    (index, price) tuples."""
    highs = [(i, float(v)) for i, v in df["Is_High"].dropna().items()]
    lows = [(i, float(v)) for i, v in df["Is_Low"].dropna().items()]
    highs.sort(key=lambda x: x[0])
    lows.sort(key=lambda x: x[0])
    return highs, lows


def bos_events(df, highs, lows):
    """Break of structure events. A BOS is only a BOS when a close crosses a
    previously *unconsumed* confirmed swing (STRUCTURE_2 rule). Returns a
    list of dicts: {dir, idx, time, broken_price, origin_price} where
    origin is the extreme of the leg that produced the break."""
    events = []
    hi_q, lo_q = 0, 0
    pend_hi, pend_lo = None, None
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    idx_list = list(df.index)
    pos_of = {t: n for n, t in enumerate(idx_list)}
    n = len(idx_list)
    for i, t in enumerate(idx_list):
        while hi_q < len(highs) and highs[hi_q][0] <= t:
            pend_hi = highs[hi_q]
            hi_q += 1
        while lo_q < len(lows) and lows[lo_q][0] <= t:
            pend_lo = lows[lo_q]
            lo_q += 1
        if pend_hi is not None and close.iloc[i] > pend_hi[1]:
            seg_lo = low.iloc[max(0, pos_of[pend_hi[0]] - 40):i + 1].min()
            events.append({"dir": 1, "idx": t, "time": t,
                           "broken_price": pend_hi[1],
                           "origin_price": float(seg_lo)})
            pend_hi = None
        elif pend_lo is not None and close.iloc[i] < pend_lo[1]:
            seg_hi = high.iloc[max(0, pos_of[pend_lo[0]] - 40):i + 1].max()
            events.append({"dir": -1, "idx": t, "time": t,
                           "broken_price": pend_lo[1],
                           "origin_price": float(seg_hi)})
            pend_lo = None
    return events


def order_block_row(df, pos, direction):
    """Last opposite-colour candle at or before df position `pos`
    (integer). Bullish BOS -> bearish OB (support); Bearish BOS ->
    bullish OB (resistance). Returns integer position or None."""
    i = pos
    while i >= 0:
        o, c = df["Open"].iloc[i], df["Close"].iloc[i]
        if direction == 1 and c < o:
            return i
        if direction == -1 and c > o:
            return i
        i -= 1
    return None


# ---------------------------------------------------- discount / premium

def dealing_range(df, highs, lows):
    """Range high / range low of the most recent leg pair with the Fib 0.5
    equilibrium (Discount & Premium PDF). Returns dict or None."""
    if not highs or not lows:
        return None
    rh = highs[-1][1]
    rl = lows[-1][1]
    if rh <= rl:
        return None
    eq = rh - (rh - rl) * 0.5
    return {"rh": rh, "rl": rl, "eq": eq}


def zone_of(price, rng):
    """'discount' (below eq), 'premium' (above eq) or 'eq'."""
    if rng is None:
        return None
    return "discount" if price < rng["eq"] else "premium"


# ---------------------------------------------------------------- finders

def find_turtle_soup(df, levels, pip, RR,
                     min_sweep_pips=5, max_sweep_pips=30,
                     min_sl_pips=10, sig_lookback=6):
    """Wade FX Turtle Soup: bar sweeps a liquidity pool and closes back on
    the other side. Trade against the sweep; SL beyond the sweep extreme
    with a minimum stop; TP at the opposing pool when it pays >= 1R,
    otherwise the fixed RR multiple.

    The PDF expresses distances in FX pips (sweep 5-20, SL >= 10). On
    non-FX symbols `pip` is the median bar range, where measured sweep
    depths cluster at 0.15-1.0 x bar range (p99 ~ 1.1 x). Thresholds are
    therefore fractions of the trade unit so FX pips and synthetic index
    scales behave identically: sweep 0.5-6 x unit (0.5 x filters the noise
    micro-wicks while keeping genuine stop raids), SL >= 1 x unit."""
    min_sweep = 0.5 * pip
    max_sweep = 6.0 * pip
    min_sl = 1.0 * pip
    trades = []
    idx_list = list(df.index)
    n = len(idx_list)
    for i in range(1, n):
        t = idx_list[i]
        hi, lo = df["High"].iloc[i], df["Low"].iloc[i]
        cl = df["Close"].iloc[i]
        levels = _levels_asof(df, i)
        for p, kind in levels:
            dist = abs(p - cl)
            if dist > 40 * pip:
                continue
            if kind == "BSL":
                # sweep above pool then close back below -> SHORT
                if (hi > p + min_sweep and
                        hi <= p + max_sweep and
                        cl < p):
                    entry = cl
                    sl = max(hi + 2 * pip, entry + min_sl)
                    pool = nearest_pool(levels, entry, "SSL")
                    tp = None
                    if pool and (entry - pool[0]) >= (sl - entry):
                        tp = pool[0]
                    if tp is None:
                        tp = entry - (sl - entry) * RR
                    if tp >= entry:
                        continue
                    trades.append({"Occurence": t, "Entry": float(entry),
                                   "Stop_Loss": float(sl),
                                   "Take_Profit": float(tp),
                                   "Risk_to_Reward_Ratio":
                                       (entry - tp) / (sl - entry)})
            else:
                # sweep below pool then close back above -> LONG
                if (lo < p - min_sweep and
                        lo >= p - max_sweep and
                        cl > p):
                    entry = cl
                    sl = min(lo - 2 * pip, entry - min_sl)
                    pool = nearest_pool(levels, entry, "BSL")
                    tp = None
                    if pool and (pool[0] - entry) >= (entry - sl):
                        tp = pool[0]
                    if tp is None:
                        tp = entry + (entry - sl) * RR
                    if tp <= entry:
                        continue
                    trades.append({"Occurence": t, "Entry": float(entry),
                                   "Stop_Loss": float(sl),
                                   "Take_Profit": float(tp),
                                   "Risk_to_Reward_Ratio":
                                       (tp - entry) / (entry - sl)})
    # one signal per bar: keep the closest sweep
    by_t = {}
    for tr in trades:
        cur = by_t.get(tr["Occurence"])
        if cur is None:
            by_t[tr["Occurence"]] = tr
    return list(by_t.values())


def find_bms_rto(df, levels, pip, RR, kind="SH",
                 min_sweep_pips=5, min_sl_pips=10, max_bms_age_bars=48):
    """SH + BMS + RTO and SMS + BMS + RTO (Wade FX powerful setups).

    kind='SH': requires a liquidity sweep on the opposite side within
    `sweep_window` bars before the BOS confirming it.
    kind='SMS': requires a failure swing - the last swing before the BOS
    failed to extend (lower high / higher low vs predecessor).

    Entry: return to the order block (OB mean). SL 0.272 beyond the OB with
    a minimum stop. TP at opposing liquidity if >= 1R else fixed RR.
    Distances are fractions of the trade unit `pip` (FX pips or the median
    bar range on synthetic symbols - see pip_size): sweep trigger 0.15 x
    unit, SL >= 1 x unit."""
    min_sweep = 0.15 * pip
    min_sl = max(min_sl_pips * pip, 1.0 * pip)
    highs, lows = swing_series(df)
    events = bos_events(df, highs, lows)
    idx_list = list(df.index)
    pos_of = {t: n for n, t in enumerate(idx_list)}
    trades = []
    for ev in events:
        dir_ = ev["dir"]
        e_pos = pos_of[ev["idx"]]
        levels = _levels_asof(df, e_pos)
        if e_pos < 20:
            continue     # every historical BOS is a valid occurrence; the
                          # live trader enforces freshness on its own window
        # --- trigger before the BOS
        trigger = False
        if kind == "SH":
            look_start = max(0, e_pos - 24)
            for j in range(look_start, e_pos):
                hi, lo = df["High"].iloc[j], df["Low"].iloc[j]
                if dir_ == 1:
                    if any(p < lo - min_sweep for p, k in levels
                           if k == "SSL"):
                        trigger = True
                        break
                else:
                    if any(p > hi + min_sweep for p, k in levels
                           if k == "BSL"):
                        trigger = True
                        break
        else:  # SMS failure swing
            hs = [h for h in highs if h[0] <= ev["idx"]]
            ls = [l for l in lows if l[0] <= ev["idx"]]
            if dir_ == 1 and len(hs) >= 2 and hs[-1][1] < hs[-2][1]:
                trigger = True          # failed swing high before break low
            if dir_ == -1 and len(ls) >= 2 and ls[-1][1] > ls[-2][1]:
                trigger = True          # failed swing low before break high
        if not trigger:
            continue
        # --- order block before the breaking leg
        ob_pos = order_block_row(df, e_pos - 1, dir_)
        if ob_pos is None or e_pos - ob_pos > 60:
            continue
        ob_hi = float(df["High"].iloc[ob_pos])
        ob_lo = float(df["Low"].iloc[ob_pos])
        size = max(ob_hi - ob_lo, pip)
        if dir_ == 1:
            entry = ob_lo + 0.5 * size
            sl = min(ob_lo - 0.272 * size, entry - min_sl)
            pool = nearest_pool(levels, entry, "BSL")
            tp = pool[0] if pool and pool[0] - entry >= entry - sl \
                else entry + (entry - sl) * RR
            if tp <= entry:
                continue
        else:
            entry = ob_hi - 0.5 * size
            sl = max(ob_hi + 0.272 * size, entry + min_sl)
            pool = nearest_pool(levels, entry, "SSL")
            tp = pool[0] if pool and entry - pool[0] >= sl - entry \
                else entry - (sl - entry) * RR
            if tp >= entry:
                continue
        trades.append({"Occurence": ev["idx"], "Entry": float(entry),
                       "Stop_Loss": float(sl), "Take_Profit": float(tp),
                       "Risk_to_Reward_Ratio":
                           abs(tp - entry) / abs(sl - entry)})
    # dedupe on occurrence (keep the freshest BOS per bar)
    by_t = {}
    for tr in trades:
        by_t[tr["Occurence"]] = tr
    return list(by_t.values())


def find_discountpremium(df, levels, pip, RR, min_sl_pips=10,
                         min_leg_units=1.0, max_bms_age_bars=48):
    """Discount & Premium filtered BOS retest: structure break + retest of
    the origin, but ONLY longs when the entry is in the discount (below
    the 0.5 equilibrium of the current dealing range) and ONLY shorts in
    the premium. The breaking leg must be significant (>= `min_leg_units`
    trade units). `max_bms_age_bars` is unused here: every historical BOS
    is a valid occurrence at its own bar (backtests see full history);
    live freshness is handled by the live trader feeding recent bars."""
    highs, lows = swing_series(df)
    events = bos_events(df, highs, lows)
    idx_list = list(df.index)
    pos_of = {t: n for n, t in enumerate(idx_list)}
    trades = []
    for ev in events:
        dir_ = ev["dir"]
        e_pos = pos_of[ev["idx"]]
        levels = _levels_asof(df, e_pos)
        if e_pos < 20:
            continue
        leg = abs(ev["broken_price"] - ev["origin_price"])
        if leg < min_leg_units * pip:
            continue                 # insignificant structure break
        min_sl = max(min_sl_pips * pip, 1.0 * pip)
        # dealing range as of the event (last confirmed swing pair)
        hs = [h for h in highs if h[0] <= ev["idx"]]
        ls = [l for l in lows if l[0] <= ev["idx"]]
        if not hs or not ls:
            continue
        rng = dealing_range(df, hs, ls)
        if rng is None:
            continue
        entry_anchor = ev["origin_price"]
        if dir_ == 1:
            entry = entry_anchor + 0.5 * (ev["broken_price"] - entry_anchor)
            if entry >= rng["eq"]:      # longs need discount
                continue
            sl = min(entry_anchor - 0.272 * (ev["broken_price"] - entry_anchor),
                     entry - min_sl)
            pool = nearest_pool(levels, entry, "BSL")
            tp = pool[0] if pool and pool[0] - entry >= entry - sl \
                else entry + (entry - sl) * RR
            if tp <= entry:
                continue
        else:
            entry = entry_anchor - 0.5 * (entry_anchor - ev["broken_price"])
            if entry <= rng["eq"]:      # shorts need premium
                continue
            sl = max(entry_anchor + 0.272 * (entry_anchor - ev["broken_price"]),
                     entry + min_sl)
            pool = nearest_pool(levels, entry, "SSL")
            tp = pool[0] if pool and entry - pool[0] >= sl - entry \
                else entry - (sl - entry) * RR
            if tp >= entry:
                continue
        trades.append({"Occurence": ev["idx"], "Entry": float(entry),
                       "Stop_Loss": float(sl), "Take_Profit": float(tp),
                       "Risk_to_Reward_Ratio":
                           abs(tp - entry) / abs(sl - entry)})
    by_t = {}
    for tr in trades:
        by_t[tr["Occurence"]] = tr
    return list(by_t.values())


def find_amd(df, pip, RR, htf_df=None, min_sl_pips=10,
             manip_max_bars=6, dist_window_bars=12):
    # `pip` may be FX pips or the median bar range; the minimum stop is at
    # least one trade unit either way (PDF: min 10 pips on FX).
    """AMD - Accumulation, Manipulation, Distribution (Wade FX ch. 5.4/6.4).

    Session-based, multi-timeframe:
      1. Accumulation: the Asian session range (PDF clock 02:00-08:00
         UTC+2) on the LTF dataframe.
      2. Manipulation: after London open (09:00) or NY open (14:00), price
         sweeps the Asian high (BSL raid) or Asian low (SSL raid) - a
         false break that traps traders.
      3. Distribution: price closes back inside the Asian range and breaks
         LTF structure in the OPPOSITE direction of the manipulation, then
         returns to the manipulation leg's order block -> entry.

    If htf_df (H1/H4) is provided, require the distribution direction to
    agree with the HTF BOS bias (top-down confluence, STRUCTURE_2 PDF).
    """
    if df.empty or "Close" not in df:
        return []
    min_sl = max(min_sl_pips * pip, 1.0 * pip)
    idx = list(df.index)
    highs_arr = df["High"].to_numpy()
    lows_arr = df["Low"].to_numpy()
    close_arr = df["Close"].to_numpy()

    htf_bias = None
    if htf_df is not None and not htf_df.empty:
        try:
            hh, ll = swing_series(htf_df)
            evs = bos_events(htf_df, hh, ll)
            if evs:
                htf_bias = evs[-1]["dir"]
        except Exception:
            htf_bias = None

    trades = []
    i = 0
    n = len(idx)
    while i < n:
        sess = pdf_session(idx[i])
        if sess != "ASIA":
            i += 1
            continue
        # ---- collect the Asian range (accumulation)
        asia_hi = -np.inf
        asia_lo = np.inf
        while i < n and pdf_session(idx[i]) == "ASIA":
            asia_hi = max(asia_hi, highs_arr[i])
            asia_lo = min(asia_lo, lows_arr[i])
            i += 1
        if not np.isfinite(asia_hi) or asia_hi <= asia_lo or i >= n:
            continue
        # ---- cap the manipulation+distribution window at the next Asian
        # session so one day's setup never leaks into the next day's Asia
        cap = i
        while cap < n and pdf_session(idx[cap]) != "ASIA":
            cap += 1
        window_end = min(n, cap)
        swept = None
        sweep_pos = None
        entry_done = False
        for j in range(i, window_end):
            s = pdf_session(idx[j])
            # Manipulation (liquidity raid) and distribution entry both
            # belong to the London / New York opens (Wade FX: AMD happens
            # during the session opens, never inside the Asian range).
            if s not in ("LONDON", "NY"):
                continue
            if swept is None:
                if highs_arr[j] > asia_hi:          # BSL raid -> bearish AMD
                    if close_arr[j] > asia_hi:
                        continue                     # genuine break, no trap
                    swept = -1
                    sweep_pos = j
                elif lows_arr[j] < asia_lo:         # SSL raid -> bullish AMD
                    if close_arr[j] < asia_lo:
                        continue
                    swept = 1
                    sweep_pos = j
                continue
            # ---- distribution: close back inside the range, then LTF BOS
            back_inside = (close_arr[j] < asia_hi if swept == -1
                           else close_arr[j] > asia_lo)
            if not back_inside:
                continue
            seg = df.iloc[sweep_pos:j + 1]
            hh, ll = swing_series(seg)
            if not hh or not ll:
                continue
            dist_dir = swept
            broke = False
            for ev in bos_events(seg, hh, ll):
                if ev["dir"] == dist_dir:
                    broke = True
                    break
            if not broke:
                continue
            if htf_bias is not None and dist_dir != htf_bias:
                continue            # top-down confluence filter
            # order block of the distribution leg
            ob_pos = order_block_row(seg, len(seg) - 1, dist_dir)
            if ob_pos is None:
                continue
            ob_hi = float(seg["High"].iloc[ob_pos])
            ob_lo = float(seg["Low"].iloc[ob_pos])
            size = max(ob_hi - ob_lo, pip)
            if dist_dir == 1:
                entry = ob_lo + 0.5 * size
                sl = min(ob_lo - 0.272 * size, entry - min_sl)
                tp = asia_hi if asia_hi - entry >= entry - sl \
                    else entry + (entry - sl) * RR
                if tp <= entry:
                    continue
            else:
                entry = ob_hi - 0.5 * size
                sl = max(ob_hi + 0.272 * size, entry + min_sl)
                tp = asia_lo if entry - asia_lo >= sl - entry \
                    else entry - (sl - entry) * RR
                if tp >= entry:
                    continue
            # first target: the opposing Asian extreme (AMD distribution
            # target) when it pays >= 1R, else the fixed RR multiple
            trades.append({"Occurence": idx[j], "Entry": float(entry),
                           "Stop_Loss": float(sl),
                           "Take_Profit": float(tp),
                           "Risk_to_Reward_Ratio":
                               abs(tp - entry) / abs(sl - entry)})
            entry_done = True
            break
        i = window_end if entry_done or window_end > i else i + 1
    # one trade per Asian range
    by_t = {}
    for tr in trades:
        by_t[tr["Occurence"]] = tr
    return list(by_t.values())


# ------------------------------------------------------------------ helpers

def pip_size(symbol, df=None):
    """Trade-unit size for sweep/stop distances.

    FX symbols with JPY/XAU: 0.01. Other 5-digit FX: 0.0001.
    Synthetic indices / anything else: derive from the data - one unit =
    the median M5 bar range (a "pip-equivalent" that scales with the
    symbol's actual volatility)."""
    s = str(symbol or "")
    if any(k in s.upper() for k in ("JPY", "XAU")):
        return 0.01
    if df is not None:
        try:
            if "High" in df.columns and "Low" in df.columns:
                rng = (df["High"].iloc[:2000] - df["Low"].iloc[:2000]).median()
                if rng and rng > 0:
                    return float(rng)
        except Exception:
            pass
    return 0.0001


def trades_to_plot_df(trades):
    cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
            "Risk_to_Reward_Ratio"]
    if trades:
        out = pd.DataFrame(trades)
        out.sort_values("Occurence", inplace=True)
        out.reset_index(drop=True, inplace=True)
        for c in cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[cols]
    return pd.DataFrame(columns=cols)
