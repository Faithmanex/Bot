"""
SMC engine implementing the three strategy PDFs:

1) "Market Structure And Powerful Setups" (WADE_FX_SETUPS):
   - BMS = close beyond a confirmed swing high/low; trade in BMS direction,
     wait for retracement to 50% / OTE (0.62 / 0.705 / 0.79).
   - Liquidity: BSL rests above PMH/PWH/PDH/HOD/old highs/equal highs;
     SSL rests below PML/PWL/PDL/LOD/old lows/equal lows.
   - Turtle Soup: sweep of a liquidity pool by ~5-20 pips then close back ->
     trade against the sweep, minimum 10 pip SL.
   - SH + BMS + RTO and SMS + BMS + RTO: trigger, structure break, then
     return to the order block (last opposite candle before the BMS move).
   - Confluence: need >= 2 factors (session, HTF alignment, level quality, OTE...).

2) "STRUCTURE 2": top-down. Map H1 structure (swings / BMS / OB), only drop to
   LTF when price is at an HTF level. A BOS is only a BOS when a swing high or
   swing low has been broken.

3) "Discount & Premium": Gann/Fib 0.5 equilibrium of the dealing range
   (range high -> range low). Longs only in discount (below 0.5), shorts only
   in premium (above 0.5); PD arrays (OBs) frame entries in the correct half.

Pure logic, no MT5 calls - fed with bar dicts (time, open, high, low, close).
Bar lists must be chronological (oldest first) and exclude the forming bar.
"""

K_SWING_H1 = 3   # bars each side to confirm a swing on HTF
K_SWING_M15 = 3  # bars each side to confirm a swing on LTF
OTE_FIBS = (0.62, 0.705, 0.79)          # optimal trade entry band
EQ_TOL_PIPS = 3.0                         # "at equilibrium" tolerance
EQUAL_TOL_PIPS = 8.0                     # equal highs/lows tolerance


# ---------------------------------------------------------------- swings / BMS

def find_swings(bars, k=K_SWING_M15):
    """Confirmed swing highs/lows: (idx, time, price), chronological."""
    highs, lows = [], []
    n = len(bars)
    for i in range(k, n - k):
        win = bars[i - k:i + k + 1]
        c = bars[i]
        if c['high'] == max(b['high'] for b in win):
            highs.append((i, c['time'], c['high']))
        if c['low'] == min(b['low'] for b in win):
            lows.append((i, c['time'], c['low']))
    return {'highs': highs, 'lows': lows}


def bms_events(bars, k=K_SWING_M15):
    """BMS events per STRUCTURE_2 / Wade FX: a close through the most recent
    *unconsumed* confirmed swing. Returns chronological events:
      {'dir': +1|-1, 'idx', 'time', 'broken_price', 'origin_price'}
    origin = the opposite swing that started the breaking leg.
    """
    sw = find_swings(bars, k)
    events = []
    pend_hi = None    # next unconsumed confirmed swing high
    pend_lo = None
    hi_i = lo_i = 0   # pointers into swing lists
    for i, b in enumerate(bars):
        # publish swings that got confirmed by bar i (k bars passed)
        while hi_i < len(sw['highs']) and sw['highs'][hi_i][0] <= i - k:
            h = sw['highs'][hi_i]
            if pend_hi is None or h[0] > pend_hi[0]:
                pend_hi = h
            hi_i += 1
        while lo_i < len(sw['lows']) and sw['lows'][lo_i][0] <= i - k:
            l = sw['lows'][lo_i]
            if pend_lo is None or l[0] > pend_lo[0]:
                pend_lo = l
            lo_i += 1
        if pend_hi and b['close'] > pend_hi[2]:
            # origin of the breaking leg: lowest low since the broken swing
            seg = bars[pend_hi[0]:i + 1]
            origin = min(x['low'] for x in seg)
            events.append({'dir': +1, 'idx': i, 'time': b['time'],
                           'broken_price': pend_hi[2], 'origin_price': origin})
            pend_hi = None
        elif pend_lo and b['close'] < pend_lo[2]:
            seg = bars[pend_lo[0]:i + 1]
            origin = max(x['high'] for x in seg)
            events.append({'dir': -1, 'idx': i, 'time': b['time'],
                           'broken_price': pend_lo[2], 'origin_price': origin})
            pend_lo = None
    return events, sw


# ------------------------------------------------- dealing range / D&P zones

def dealing_range(h1_bars):
    """Discount/Premium PDF: range high to range low of the current H1 swing
    range -> equilibrium 0.5, premium above, discount below. Also the OTE band
    of the most recent H1 impulse leg (for confluence scoring).
    Returns dict or None if swings missing.
    """
    _, sw = bms_events(h1_bars, K_SWING_H1)
    if not sw['highs'] or not sw['lows']:
        return None
    last_hi = sw['highs'][-1]
    last_lo = sw['lows'][-1]
    rh, rl = last_hi[2], last_lo[2]
    eq = (rh + rl) / 2.0
    rng = rh - rl
    # OTE band of the leg between the two most recent swings
    if last_hi[0] > last_lo[0]:
        # up leg: low -> high, retracement down into 0.62-0.79
        ote_long = (rh - OTE_FIBS[2] * rng, rh - OTE_FIBS[0] * rng)
        ote_short = None
    else:
        ote_long = None
        ote_short = (rl + OTE_FIBS[0] * rng, rl + OTE_FIBS[2] * rng)
    return {'rh': rh, 'rl': rl, 'eq': eq, 'range': rng,
            'ote_long': ote_long, 'ote_short': ote_short,
            'swing_hi_idx': last_hi[0], 'swing_lo_idx': last_lo[0]}


def zone_of(price, rng, pip):
    """'discount' | 'premium' | 'eq' relative to H1 equilibrium."""
    if rng is None:
        return None
    eq = rng['eq']
    if abs(price - eq) <= EQ_TOL_PIPS * pip:
        return 'eq'
    return 'discount' if price < eq else 'premium'


# ------------------------------------------------------------- liquidity map

def liquidity_map(d1, w1, h1, m15, pip, n_h1=6, n_m15=8):
    """Levels where BSL (above price) / SSL (below price) rests.
    significance: 3 = HTF pool (PDH/PDL/PWH/PWL/equal highs/lows),
                  2 = H1 old high/low, 1 = M15 swing, 0 = HOD/LOD.
    """
    levels = []

    def add(label, price, sig):
        if price and price > 0:
            levels.append({'label': label, 'price': float(price), 'sig': sig})

    if len(d1) >= 2:
        pdh, pdl = d1[-2]['high'], d1[-2]['low']
        add('PDH', pdh, 3)
        add('PDL', pdl, 3)
        add('HOD', d1[-1]['high'], 0)
        add('LOD', d1[-1]['low'], 0)
    if len(w1) >= 2:
        add('PWH', w1[-2]['high'], 3)
        add('PWL', w1[-2]['low'], 3)

    _, sw_h1 = bms_events(h1, K_SWING_H1)
    his = sw_h1['highs'][-n_h1:]
    los = sw_h1['lows'][-n_h1:]
    for j, (idx, t, p) in enumerate(his):
        add(f'H1OLDHIGH{j}', p, 2)
    for j, (idx, t, p) in enumerate(los):
        add(f'H1OLDLOW{j}', p, 2)

    # equal highs / lows (two H1 swings within tolerance) - retail resistance
    for j in range(len(his) - 1):
        for m in range(j + 1, len(his)):
            if abs(his[j][2] - his[m][2]) <= EQUAL_TOL_PIPS * pip:
                add(f'EQH_{j}_{m}', max(his[j][2], his[m][2]), 3)
    for j in range(len(los) - 1):
        for m in range(j + 1, len(los)):
            if abs(los[j][2] - los[m][2]) <= EQUAL_TOL_PIPS * pip:
                add(f'EQL_{j}_{m}', min(los[j][2], los[m][2]), 3)

    _, sw_m15 = bms_events(m15, K_SWING_M15)
    for j, (idx, t, p) in enumerate(sw_m15['highs'][-n_m15:]):
        add(f'M15HIGH{j}', p, 1)
    for j, (idx, t, p) in enumerate(sw_m15['lows'][-n_m15:]):
        add(f'M15LOW{j}', p, 1)

    levels.sort(key=lambda L: L['price'])
    return levels


# ---------------------------------------------------------- Turtle Soup (M5)

def turtle_soup_signals(m5_completed, levels, pip, lookback=6,
                        min_sweep=5.0, max_sweep=30.0, max_chase=15.0):
    """Wade FX Turtle Soup: M5 wick sweeps a level by >= 5 pips (guideline
    5-20) and the bar closes back on the other side -> trade against the
    sweep. Returns fresh signals based on the most recent completed bar.
    """
    if not m5_completed:
        return []
    last = m5_completed[-1]
    signals = []
    for L in levels:
        p = L['price']
        # SSL swept below -> Turtle Soup LONG
        if last['low'] < p - min_sweep * pip and last['close'] > p:
            depth = (p - last['low']) / pip
            chase = (last['close'] - p) / pip
            if depth <= max_sweep and chase <= max_chase:
                signals.append({'kind': 'TS', 'dir': +1, 'level': L,
                                'sweep_extreme': last['low'],
                                'depth_pips': depth, 'bar_time': last['time'],
                                'signal_price': last['close']})
        # BSL swept above -> Turtle Soup SHORT
        if last['high'] > p + min_sweep * pip and last['close'] < p:
            depth = (last['high'] - p) / pip
            chase = (p - last['close']) / pip
            if depth <= max_sweep and chase <= max_chase:
                signals.append({'kind': 'TS', 'dir': -1, 'level': L,
                                'sweep_extreme': last['high'],
                                'depth_pips': depth, 'bar_time': last['time'],
                                'signal_price': last['close']})
    return signals


# ------------------------------------------------- SH / SMS + BMS + RTO (M15)

def order_block(bars, bms_idx, dir_):
    """Last opposite-colour candle before the impulse that produced the BMS.
    dir_ = +1 bullish BMS -> bearish OB candle; -1 bearish BMS -> bullish OB.
    """
    i = bms_idx
    while i >= 0:
        c = bars[i]
        bear = c['close'] < c['open']
        bull = c['close'] > c['open']
        if dir_ == +1 and bear:
            return {'idx': i, 'time': c['time'], 'high': c['high'],
                    'low': c['low'], 'open': c['open'], 'close': c['close']}
        if dir_ == -1 and bull:
            return {'idx': i, 'time': c['time'], 'high': c['high'],
                    'low': c['low'], 'open': c['open'], 'close': c['close']}
        i -= 1
    return None


def rto_setups(m15_completed, levels, pip, sweep_lookback=12,
               max_bms_age_bars=48):
    """SH+BMS+RTO and SMS+BMS+RTO on M15. Only BMS events no older than
    `max_bms_age_bars` bars (12h) are considered - per the PDFs we trade
    fresh structure, not stale levels.

    For each fresh BMS event:
      * SH variant  : a liquidity level on the opposite side was swept
                      (wick beyond by >= 5 pips) within `sweep_lookback` bars
                      before the BMS -> sweep confirm.
      * SMS variant : the swing that failed (before the BMS leg) made a
                      lower high / higher low vs its predecessor.
    Then price must Return To the OB -> we emit a pending-limit setup at the
    OB mean threshold, SL beyond the OB (0.272 extension), TP at opposing
    liquidity (RR >= 1) or 2R.
    """
    if len(m15_completed) < 40:
        return []
    events, sw = bms_events(m15_completed, K_SWING_M15)
    if not events:
        return []
    n = len(m15_completed)
    setups = []
    for ev in events[-3:]:                      # only recent events
        if n - 1 - ev['idx'] > max_bms_age_bars:
            continue                             # stale structure
        dir_ = ev['dir']
        idx = ev['idx']
        # ---- trigger: sweep of opposite-side liquidity just before BMS
        trig = None
        for L in levels:
            p = L['price']
            for j in range(max(0, idx - sweep_lookback), idx):
                b = m15_completed[j]
                if dir_ == +1 and b['low'] < p - 5 * pip and b['close'] > p:
                    # SSL sweep before bullish BMS
                    trig = {'type': 'SH', 'level': L, 'extreme': b['low'],
                            'bar_time': b['time']}
                    break
                if dir_ == -1 and b['high'] > p + 5 * pip:
                    trig = {'type': 'SH', 'level': L, 'extreme': b['high'],
                            'bar_time': b['time']}
                    break
            if trig and trig['type'] == 'SH':
                break
        # ---- SMS: failure swing context (prior swing failed to extend)
        if trig is None:
            if dir_ == +1:
                lows = [s for s in sw['lows'] if s[0] < idx]
                highs = [s for s in sw['highs'] if s[0] < idx]
                if len(highs) >= 2 and len(lows) >= 1:
                    if highs[-1][2] < highs[-2][2] and lows[-1][2] > lows[-2][2]:
                        trig = {'type': 'SMS', 'level': None, 'extreme': None,
                                'bar_time': None}
            else:
                highs = [s for s in sw['highs'] if s[0] < idx]
                lows = [s for s in sw['lows'] if s[0] < idx]
                if len(lows) >= 2 and len(highs) >= 2:
                    if lows[-1][2] > lows[-2][2] and highs[-1][2] < highs[-2][2]:
                        trig = {'type': 'SMS', 'level': None, 'extreme': None,
                                'bar_time': None}
        if trig is None:
            continue
        # ---- order block + entry / SL / TP
        ob = order_block(m15_completed, idx - 1, dir_)
        if ob is None:
            continue
        h, l = ob['high'], ob['low']
        size = max(h - l, pip)
        if dir_ == +1:
            entry = l + 0.5 * size                       # OB mean threshold
            sl = l - 0.272 * size
        else:
            entry = h - 0.5 * size
            sl = h + 0.272 * size
        setups.append({'kind': trig['type'] + '+BMS+RTO', 'dir': dir_,
                       'bms_time': ev['time'], 'trigger': trig,
                       'ob': ob, 'entry': entry, 'sl': sl,
                       'level': trig['level']})
    return setups


def pick_tp(entry, sl, dir_, levels, pip, min_rr=1.0, default_rr=2.0):
    """1st target = nearest opposing liquidity giving RR >= min_rr
    (Wade FX charts: 1st target is the liquidity pool on the other side)."""
    risk = abs(entry - sl)
    if risk <= 0:
        return None, None
    best = None
    if dir_ == +1:
        cands = [L for L in levels if L['price'] > entry + min_rr * risk]
        cands.sort(key=lambda L: L['price'])
        best = cands[0]['price'] if cands else entry + default_rr * risk
    else:
        cands = [L for L in levels if L['price'] < entry - min_rr * risk]
        cands.sort(key=lambda L: -L['price'])
        best = cands[0]['price'] if cands else entry - default_rr * risk
    return best, abs(best - entry) / risk


# ------------------------------------------------------------- sessions

def session_windows(now_utc):
    """Active session name(s) using the PDF delimitations (PDF clock = UTC+2):
    Asian 02-08, London 09-12, NY 14-17."""
    pdf_clock = now_utc.hour + 2 + now_utc.minute / 60.0
    pdf_clock = pdf_clock % 24
    out = []
    if 2 <= pdf_clock < 8:
        out.append('ASIA')
    if 9 <= pdf_clock < 12:
        out.append('LONDON')
    if 14 <= pdf_clock < 17:
        out.append('NY')
    return out
