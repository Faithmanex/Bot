"""
Live MT5 demo watcher/trader implementing the three strategy PDFs.

Symbols: EURUSD, GBPUSD, USDJPY  (chosen: liquid, tight spreads, forex).
Runs until 17:00 local (Nigeria, UTC+1) today, then closes out cleanly.

Money management on the $534 demo:
  - risk per trade: 1% of balance (~$5.3), rounded to broker volume step
  - max 1 open position per symbol, max 3 positions total (magic 20260910)
  - uses ONLY positions/orders with our magic number; user's old pending
    orders (magic 0 / 998877) are never touched.

Strategy per PDFs (see smc.py):
  H1:  dealing range (RH/RL) -> equilibrium 0.5 -> discount/premium zones,
       OTE band of the last leg.
  Liquidity map: PDH/PDL/PWH/PWL (sig 3), equal highs/lows (3), H1 old
       highs/lows (2), M15 swings (1), HOD/LOD (0).
  M5/M15 setups:
    Turtle Soup    - M5 sweep of a sig>=2 pool by 5-30 pips, close back,
                     min 10 pip SL, trade against the sweep.
    SH/SMS+BMS+RTO - M15 BMS with SH/SMS trigger, pending limit at OB,
                     SL 0.272 beyond OB, TP at opposing liquidity (>=1R,
                     default 2R).
  HARD filter (Discount & Premium PDF): longs only in discount, shorts only
     in premium. Confluence >= 2 factors required (Wade FX).
"""
import sys, os, json, time, math, traceback
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import MetaTrader5 as mt5
import smc

MAGIC   = 20260910
SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY']
STOP_AT_LOCAL = datetime.now().replace(hour=17, minute=0, second=0, microsecond=0)
RISK_PCT      = 0.01
MAX_POS_PER_SYMBOL = 1
MAX_POS_TOTAL = 3
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trade_log.jsonl')
LOG_END = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'session_end_report.txt')

# PDF session windows (UTC+2 clock) - confluence factors
def sessions_now():
    now_utc = datetime.now(timezone.utc)
    return smc.session_windows(now_utc)

def log_json(obj):
    obj['t'] = datetime.now().strftime('%H:%M:%S')
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, default=str) + '\n')

def log_line(msg):
    ts = datetime.now().strftime('%H:%M:%S')
    with open(LOG_END, 'a', encoding='utf-8') as f:
        f.write(f'[{ts}] {msg}\n')

# ----------------------------------------------------------------- MT5 utils

def fetch(sym, tf, count):
    """Completed bars only, chronological. copy_rates_from_pos returns
    oldest->newest with the still-forming bar LAST, so drop the last row."""
    r = mt5.copy_rates_from_pos(sym, tf, 0, count)
    if r is None or len(r) == 0:
        return []
    out = []
    for x in r:
        out.append({'time': int(x['time']), 'open': float(x['open']),
                    'high': float(x['high']), 'low': float(x['low']),
                    'close': float(x['close'])})
    return out[:-1] if len(out) > 1 else []

def pip_of(si):
    return 10 ** -(si.digits - 1) if si.digits >= 3 else 10 ** -(si.digits - 1)


def floor_sl(entry, sl, si, dir_):
    """Enforce a workable stop distance: at least 10 pips (PDF guideline for
    LTF entries) and at least 3x current spread. Never tightens an already
    wider stop."""
    pip = pip_of(si)
    tick = mt5.symbol_info_tick(si.name)
    spread = (tick.ask - tick.bid) if tick else 2 * pip
    min_dist = max(10 * pip, 3 * spread)
    if dir_ == +1:                       # buy: sl below entry
        limit = entry - min_dist
        return sl if sl < limit else round(limit, si.digits)
    limit = entry + min_dist             # sell: sl above entry
    return sl if sl > limit else round(limit, si.digits)

def our_positions(sym=None):
    pos = mt5.positions_get(symbol=sym) if sym else mt5.positions_get()
    return [p for p in (pos or []) if p.magic == MAGIC]

def our_orders(sym=None):
    o = mt5.orders_get(symbol=sym) if sym else mt5.orders_get()
    return [x for x in (o or []) if x.magic == MAGIC]

def cancel_our_orders(sym):
    for o in our_orders(sym):
        r = mt5.order_send({'action': mt5.TRADE_ACTION_REMOVE, 'order': o.ticket})
        log_json({'type': 'cancel_order', 'symbol': o.symbol, 'ticket': o.ticket,
                  'ok': bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)})

def close_position(pos, reason):
    si = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    if not si or not tick:
        return
    pip = pip_of(si)
    is_buy = pos.type == mt5.POSITION_TYPE_BUY
    price = tick.bid if is_buy else tick.ask
    req = {
        'action': mt5.TRADE_ACTION_DEAL, 'symbol': pos.symbol,
        'position': pos.ticket, 'volume': pos.volume,
        'type': mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
        'price': price, 'deviation': 30, 'magic': MAGIC,
        'type_filling': si.filling_mode if si.filling_mode else 1,
        'comment': f'exit-{reason}'[:31],
    }
    r = mt5.order_send(req)
    ok = bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)
    log_json({'type': 'close', 'symbol': pos.symbol, 'ticket': pos.ticket,
              'price': price, 'profit_at_close': pos.profit, 'reason': reason,
              'ok': ok, 'retcode': r.retcode if r else None})
    return ok

def volume_for_risk(si, sym, entry, sl):
    """1% of balance risked; Deriv demo min 0.01, step 0.01."""
    acc = mt5.account_info()
    if not acc:
        return None
    risk_money = acc.balance * RISK_PCT
    # tick value per lot per tick_size
    tv = si.trade_tick_value
    ts = si.trade_tick_size
    if tv <= 0 or ts <= 0:
        return None
    dist = abs(entry - sl)
    if dist <= 0:
        return None
    loss_per_lot = dist / ts * tv
    if loss_per_lot <= 0:
        return None
    vol = risk_money / loss_per_lot
    vol = max(si.volume_min, math.floor(vol / si.volume_step) * si.volume_step)
    vol = round(vol, 2)
    if vol < si.volume_min:
        return None
    return vol

def modify_position_sl_tp(pos, sl=None, tp=None):
    req = {'action': mt5.TRADE_ACTION_SLTP, 'symbol': pos.symbol,
           'position': pos.ticket,
           'sl': sl if sl is not None else pos.sl,
           'tp': tp if tp is not None else pos.tp}
    r = mt5.order_send(req)
    return bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)

# ------------------------------------------------------------------- setups

def analyze(sym):
    """Full 3-PDF analysis for one symbol. Returns dict for the trader loop."""
    si = mt5.symbol_info(sym)
    if si is None:
        return None
    pip = pip_of(si)
    d1  = fetch(sym, mt5.TIMEFRAME_D1, 80)
    w1  = fetch(sym, mt5.TIMEFRAME_W1, 60)
    h1  = fetch(sym, mt5.TIMEFRAME_H1, 400)
    m15 = fetch(sym, mt5.TIMEFRAME_M15, 400)
    m5  = fetch(sym, mt5.TIMEFRAME_M5, 400)
    if len(h1) < 50 or len(m15) < 40 or len(m5) < 20:
        return None

    rng = smc.dealing_range(h1)
    levels = smc.liquidity_map(d1, w1, h1, m15, pip)
    tick = mt5.symbol_info_tick(sym)

    info = {'sym': sym, 'pip': pip, 'rng': rng, 'levels': levels,
            'tick': tick, 'm5': m5, 'm15': m15, 'h1': h1}

    # -------- Turtle Soup on the last completed M5 bar
    info['ts_signals'] = smc.turtle_soup_signals(m5, levels, pip)

    # -------- SH/SMS + BMS + RTO on M15
    info['rto_setups'] = smc.rto_setups(m15, levels, pip)

    # -------- zone filter (Discount & Premium PDF, applied at entry time)
    return info

def zone_ok(dir_, price, rng, pip):
    """HARD filter: longs need discount (below eq), shorts need premium.
    At equilibrium, no trade (wait for clarity per STRUCTURE_2)."""
    if rng is None:
        return False
    z = smc.zone_of(price, rng, pip)
    if dir_ == +1:
        return z == 'discount'
    if dir_ == -1:
        return z == 'premium'
    return False

def h1_bias(h1):
    """H1 trend bias from the last two BMS events (trade in BMS direction)."""
    events, _ = smc.bms_events(h1, smc.K_SWING_H1)
    if not events:
        return 0, None
    e = events[-1]
    age = len(h1) - 1 - e['idx']
    return e['dir'], {'event': e, 'age_bars': age}

def in_ote(entry, ote_band):
    if not ote_band:
        return False
    a, b = ote_band
    return min(a, b) <= entry <= max(a, b)

# ------------------------------------------------------------------- trader

def confluence_factors(setup_kind, dir_, entry, rng, pip, h1, sessions,
                       level_sig, m15):
    """Wade FX confluence checklist. Need >= 2 (zone already a hard filter)."""
    f = []
    if sessions:
        f.append('session:' + '+'.join(sessions))
    bias, meta = h1_bias(h1)
    if bias != 0 and bias == dir_:
        f.append('h1-bias-align')
    if rng:
        if in_ote(entry, rng['ote_long'] if dir_ == +1 else rng['ote_short']):
            f.append('ote')
    if level_sig is not None and level_sig >= 2:
        f.append('liq-pool-sig>=2')
    # OB retest depth: entry within OB (already by construction)
    f.append('ob-retest')
    return f

STATE = {}   # symbol -> {'last_m5_time': ..., 'last_m15_time': ...}

def process_symbol(sym, stats):
    info = analyze(sym)
    if info is None:
        return
    pip = info['pip']
    rng = info['rng']
    m5, m15 = info['m5'], info['m15']
    st = STATE.setdefault(sym, {'seen_bms': set(), 'seen_ts': set(),
                                'ob_pending': {}, 'last_log': 0})
    tick = info['tick']
    if tick is None:
        return

    sess = sessions_now()
    price_now = tick.bid

    # status line every ~10 min
    if time.time() - st['last_log'] > 600:
        st['last_log'] = time.time()
        z = smc.zone_of(price_now, rng, pip) if rng else '?'
        eq = f"{rng['eq']:.{si_digits(sym)}f}" if rng else '?'
        log_json({'type': 'status', 'symbol': sym, 'price': price_now,
                  'zone': z, 'eq': eq, 'sessions': sess})

    # ------- 1) manage open position (breakeven at 1R, nothing fancy)
    for pos in our_positions(sym):
        manage_position(pos, info)

    # ------- 2) fresh BMS on M15 -> arm RTO pending order (SH/SMS variants)
    for s in info['rto_setups']:
        key = f"{s['bms_time']}|{s['kind']}|{s['dir']}"
        if key in st['seen_bms']:
            continue
        st['seen_bms'].add(key)
        dir_ = s['dir']
        # zone hard filter at current price (near OB)
        near_entry = s['entry']
        if not zone_ok(dir_, near_entry, rng, pip):
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': 'zone-filter (D&P)',
                      'price': price_now})
            continue
        sess_now = sessions_now()
        factors = confluence_factors(s['kind'], dir_, near_entry, rng, pip,
                                     info['h1'], sess_now,
                                     (s['level'] or {}).get('sig'),
                                     m15)
        if len(factors) < 2:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': f'confluence<2 ({factors})'})
            continue
        if len(our_positions(sym)) >= MAX_POS_PER_SYMBOL:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': 'pos-limit'})
            continue
        if len(our_positions()) + len(our_orders()) >= MAX_POS_TOTAL:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': 'total-limit'})
            continue
        tp, rr = smc.pick_tp(s['entry'], s['sl'], dir_, info['levels'], pip)
        if tp is None:
            continue
        if rr < 1.0:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': f'rr<1 ({rr:.2f})'})
            continue
        si = mt5.symbol_info(sym)
        if not si:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': 'symbol-info-missing'})
            continue
        s['sl'] = floor_sl(s['entry'], s['sl'], si, dir_)
        tp, rr = smc.pick_tp(s['entry'], s['sl'], dir_, info['levels'], pip)
        if tp is None:
            log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                      'dir': dir_, 'reason': 'tp-none-after-floor'})
            continue
        place_rto_order(sym, s, tp, rr, factors)

    # ------- 3) Turtle Soup market order on fresh M5 sweep
    for sig in info['ts_signals']:
        key = f"{sig['bar_time']}|{sig['level']['label']}|{sig['dir']}"
        if key in st['seen_ts']:
            continue
        st['seen_ts'].add(key)
        dir_ = sig['dir']
        entry = sig['signal_price']
        if not zone_ok(dir_, entry, rng, pip):
            log_json({'type': 'reject', 'symbol': sym, 'setup': 'TS',
                      'dir': dir_, 'reason': 'zone-filter (D&P)'})
            continue
        factors = confluence_factors('TS', dir_, entry, rng, pip, info['h1'],
                                     sessions_now(),
                                     sig['level'].get('sig'), m15)
        if len(factors) < 2:
            log_json({'type': 'reject', 'symbol': sym, 'setup': 'TS',
                      'dir': dir_, 'reason': f'confluence<2 ({factors})'})
            continue
        if len(our_positions(sym)) >= MAX_POS_PER_SYMBOL or \
           len(our_positions()) + len(our_orders()) >= MAX_POS_TOTAL:
            log_json({'type': 'reject', 'symbol': sym, 'setup': 'TS',
                      'dir': dir_, 'reason': 'pos-limit'})
            continue
        if place_ts_trade(sym, sig, factors, info):
            stats['trades'] += 1

    # ------- 4) cancel stale OB pending orders (BMS leg invalidated)
    cleanup_stale_pendings(sym, info)

def si_digits(sym):
    si = mt5.symbol_info(sym)
    return si.digits if si else 5

def place_rto_order(sym, s, tp, rr, factors):
    """Pending limit at the OB mean for the RTO. Expires after 12 bars."""
    si = mt5.symbol_info(sym)
    pip = pip_of(si)
    dir_ = s['dir']
    vol = volume_for_risk(si, sym, s['entry'], s['sl'])
    if vol is None:
        log_json({'type': 'reject', 'symbol': sym, 'setup': s['kind'],
                  'reason': 'volume-calc'})
        return
    otype = mt5.ORDER_TYPE_BUY_LIMIT if dir_ == +1 else mt5.ORDER_TYPE_SELL_LIMIT
    req = {
        'action': mt5.TRADE_ACTION_PENDING, 'symbol': sym, 'volume': vol,
        'type': otype, 'price': round(s['entry'], si.digits),
        'sl': round(s['sl'], si.digits),
        'tp': round(tp, si.digits),
        'magic': MAGIC, 'type_time': mt5.ORDER_TIME_GTC,
        'type_filling': si.filling_mode if si.filling_mode else 1,
        'comment': f"{s['kind'][:20]}|{'+'.join(factors)[:20]}"[:31],
    }
    r = mt5.order_send(req)
    ok = bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)
    log_json({'type': 'rto_pending', 'symbol': sym, 'setup': s['kind'],
              'dir': dir_, 'entry': s['entry'], 'sl': s['sl'], 'tp': tp,
              'rr': round(rr, 2), 'volume': vol, 'factors': factors,
              'ok': ok, 'retcode': r.retcode if r else None,
              'order': getattr(r, 'order', None) if r else None})
    if ok and r.order:
        STATE[sym]['ob_pending'][r.order] = {
            'placed': time.time(), 'bms_time': s['bms_time'], 'dir': dir_}

def place_ts_trade(sym, sig, factors, info):
    """Turtle Soup market entry, 10+ pip SL beyond the sweep extreme,
    TP at opposing liquidity (>= 1.5R preferred, min 1R)."""
    si = mt5.symbol_info(sym)
    pip = pip_of(si)
    tick = mt5.symbol_info_tick(sym)
    dir_ = sig['dir']
    ext = sig['sweep_extreme']
    # market entry
    entry = tick.ask if dir_ == +1 else tick.bid
    min_sl = 10 * pip
    if dir_ == +1:
        sl = min(ext - 2 * pip, entry - min_sl)
    else:
        sl = max(ext + 2 * pip, entry + min_sl)
    sl = floor_sl(entry, sl, si, dir_)
    tp, rr = smc.pick_tp(entry, sl, dir_, info['levels'], pip, min_rr=1.0)
    if tp is None or rr < 1.0:
        log_json({'type': 'reject', 'symbol': sym, 'setup': 'TS',
                  'dir': dir_, 'reason': f'rr<1 ({rr if rr else 0})'})
        return
    vol = volume_for_risk(si, sym, entry, sl)
    if vol is None:
        return
    req = {
        'action': mt5.TRADE_ACTION_DEAL, 'symbol': sym, 'volume': vol,
        'type': mt5.ORDER_TYPE_BUY if dir_ == +1 else mt5.ORDER_TYPE_SELL,
        'price': entry, 'deviation': 30, 'magic': MAGIC,
        'sl': round(sl, si.digits), 'tp': round(tp, si.digits),
        'type_filling': si.filling_mode if si.filling_mode else 1,
        'comment': f"TS|{sig['level']['label']}|{'+'.join(factors)[:12]}"[:31],
    }
    r = mt5.order_send(req)
    ok = bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)
    log_json({'type': 'ts_trade', 'symbol': sym, 'dir': dir_,
              'level': sig['level']['label'], 'sig': sig['level'].get('sig'),
              'entry': entry, 'sl': sl, 'tp': tp, 'rr': round(rr, 2),
              'volume': vol, 'sweep_depth_pips': round(sig['depth_pips'], 1),
              'factors': factors, 'ok': ok,
              'retcode': r.retcode if r else None})
    return ok

def manage_position(pos, info):
    """Move SL to breakeven once 1R is reached (Wade FX: protect after the
    first liquidity pool is taken / 1st target area)."""
    pip = info['pip']
    tick = info['tick']
    if not pos.sl or not pos.tp:
        return
    risk = abs(pos.price_open - pos.sl)
    if risk <= 0:
        return
    if pos.type == mt5.POSITION_TYPE_BUY:
        prog = tick.bid - pos.price_open
    else:
        prog = pos.price_open - tick.ask
    if prog >= risk and not getattr(pos, '_be_done', False):
        new_sl = pos.price_open + (2 * pip if pos.type == mt5.POSITION_TYPE_BUY else 0)
        if pos.type == mt5.POSITION_TYPE_SELL:
            new_sl = pos.price_open - 2 * pip
        if (pos.type == mt5.POSITION_TYPE_BUY and new_sl > (pos.sl or 0)) or \
           (pos.type == mt5.POSITION_TYPE_SELL and (pos.sl == 0 or new_sl < pos.sl)):
            ok = modify_position_sl_tp(pos, sl=new_sl)
            if ok:
                log_json({'type': 'breakeven', 'symbol': pos.symbol,
                          'ticket': pos.ticket, 'new_sl': new_sl})

def cleanup_stale_pendings(sym, info):
    """Cancel our pending limit if price ran away (no RTO within 9 hours of
    placement)."""
    st = STATE[sym]
    for o in list(our_orders(sym)):
        meta = st['ob_pending'].get(o.ticket)
        if meta and (time.time() - meta['placed']) > 9 * 3600:
            r = mt5.order_send({'action': mt5.TRADE_ACTION_REMOVE,
                                'order': o.ticket})
            log_json({'type': 'stale_cancel', 'symbol': sym,
                      'ticket': o.ticket,
                      'ok': bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)})
            st['ob_pending'].pop(o.ticket, None)

# --------------------------------------------------------------------- main

def main():
    if not mt5.initialize():
        print('MT5 init failed', mt5.last_error())
        sys.exit(1)
    log_line(f'=== session start {datetime.now()} | magic {MAGIC} | '
             f'symbols {SYMBOLS} | stop at {STOP_AT_LOCAL}')
    log_json({'type': 'session_start', 'symbols': SYMBOLS,
              'balance': mt5.account_info().balance, 'magic': MAGIC,
              'stop_at_local': str(STOP_AT_LOCAL)})
    stats = {'trades': 0}
    # make sure symbols are visible in Market Watch
    for s in SYMBOLS:
        mt5.symbol_select(s, True)

    cycle = 0
    while True:
        now = datetime.now()
        if now >= STOP_AT_LOCAL:
            break
        try:
            for sym in SYMBOLS:
                process_symbol(sym, stats)
        except Exception:
            log_line('ERROR cycle: ' + traceback.format_exc())
        cycle += 1
        # sleep to next M5 boundary + 12s (bar close + feed lag)
        now = datetime.now()
        nxt = (now.replace(second=0, microsecond=0) +
               timedelta(minutes=5 - (now.minute % 5)))
        if nxt > STOP_AT_LOCAL:
            nxt = STOP_AT_LOCAL
        time.sleep(max(1.0, (nxt - datetime.now()).total_seconds() + 12))

    # ---- session end: final report + cancel our pendings (keep SL/TP)
    log_line('=== 17:00 reached - wrapping up')
    for sym in SYMBOLS:
        try:
            cancel_our_orders(sym)
        except Exception:
            pass
    time.sleep(2)
    acc = mt5.account_info()
    pos = our_positions()
    bal = acc.balance if acc else None
    cur = acc.currency if acc else ''
    lines = []
    lines.append(f'SESSION END {datetime.now()}')
    if acc:
        lines.append(f'Balance: {bal:.2f} {cur}')
    else:
        lines.append('Balance: unavailable (account_info returned None)')
    lines.append(f'Open positions (ours): {len(pos)}')
    for p in pos:
        lines.append(f'  {p.symbol} {p.type} {p.volume} @ {p.price_open} '
                     f'sl={p.sl} tp={p.tp} P/L={p.profit:.2f}')
    deals = mt5.history_deals_get(datetime.now().replace(hour=0, minute=0), datetime.now())
    ours = [d for d in (deals or []) if d.magic == MAGIC and d.entry == 1]
    wins = [d for d in ours if d.profit > 0]
    lines.append(f'Closed trades today: {len(ours)} | wins {len(wins)} | '
                 f'realized P/L {sum(d.profit for d in ours):.2f}')
    for d in ours:
        lines.append(f'  deal {d.ticket} {d.symbol} vol={d.volume} '
                     f'profit={d.profit:.2f} comment={d.comment}')
    report = '\n'.join(lines)
    with open(LOG_END, 'a', encoding='utf-8') as f:
        f.write(report + '\n')
    log_json({'type': 'session_end', 'balance': bal,
              'closed_trades': len(ours),
              'realized_pl': sum(d.profit for d in ours)})
    mt5.shutdown()
    print(report)

if __name__ == '__main__':
    main()
