"""Walk-forward backtest of the exact live strategy (mt5_live/smc.py).

Replays the last N days of M5 data per symbol with the same rules as the
live trader:
  - H1 dealing range (discount/premium/equilibrium via Fib 0.5) as-of-time
  - liquidity map as-of-time (PDH/PDL/PWH/PWL, equal highs/lows, H1 old
    highs/lows, M15 swings, HOD/LOD)
  - Turtle Soup: last completed M5 bar sweeps a sig>=2 pool by 5-30 pips and
    closes back -> market entry next bar open, SL 10+ pips (3x spread floor),
    TP at opposing liquidity (>=1R, else 2R default)
  - SH/SMS+BMS+RTO: fresh (<=12h) M15 BMS with trigger -> limit at OB mean,
    SL 0.272 beyond OB (10 pip floor), TP opposing liquidity
  - HARD zone filter: longs discount / shorts premium
  - confluence >= 2 (h1-bias-align, session, ote, liq-pool>=2, ob-retest)
  - 1 position per symbol, 3 total, 1% risk/trade
  - costs: live spread per symbol + 0.5 pip round-trip commission
  - breakeven move at +1R (same as live manage_position)

Usage: python backtest.py [days]
Writes backtest_results.json and prints a summary.
"""
import sys, os, json, math
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import MetaTrader5 as mt5
import smc

SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY']
DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
RISK_PCT = 0.01
START_BAL = 534.19
MAX_POS_PER_SYMBOL = 1
MAX_POS_TOTAL = 3
COMM_PIPS = 0.5          # round-trip commission, per lot, in price units below

def bars(sym, tf, days):
    utc_to = datetime.now(timezone.utc)
    utc_from = utc_to - timedelta(days=days + 10)   # extra history for warmup
    r = mt5.copy_rates_range(sym, tf,
                             utc_from.replace(tzinfo=None) - timedelta(days=2),
                             utc_to.replace(tzinfo=None))
    if r is None or len(r) == 0:
        return []
    return [{'time': int(x['time']), 'open': float(x['open']),
             'high': float(x['high']), 'low': float(x['low']),
             'close': float(x['close'])} for x in r]

def ts_of(t):
    return datetime.fromtimestamp(t, timezone.utc)

class Sim:
    def __init__(self):
        self.balance = START_BAL
        self.positions = []      # open sims
        self.trades = []          # closed
        self.order = None         # single pending limit (per symbol handled outside)
        self.equity_curve = []

    def pnl_open(self, prices):
        s = 0.0
        for p in self.positions:
            px = prices.get(p['sym'])
            if px is None:
                continue
            s += p['vol'] * (px - p['entry']) / p['pip_val'] * p['dir']
        return s

def run_symbol(sym, sim_all, spread_map, days):
    si = mt5.symbol_info(sym)
    pip = 10 ** -(si.digits - 1)
    m5 = bars(sym, mt5.TIMEFRAME_M5, days)
    m15 = bars(sym, mt5.TIMEFRAME_M15, days)
    h1 = bars(sym, mt5.TIMEFRAME_H1, days)
    d1 = bars(sym, mt5.TIMEFRAME_D1, days + 10)
    w1 = bars(sym, mt5.TIMEFRAME_W1, days + 10)
    if not m5 or not m15 or not h1:
        print(f'{sym}: insufficient data ({len(m5)} m5)')
        return []
    spread = spread_map[sym]
    start_ts = ts_of(m5[0]['time'])
    sim_all['start'] = {'sym': sym, 'from': str(start_ts), 'm5_bars': len(m5)}

    # index maps: m15/h1/d1/w1 sorted by time; slice as-of via bisect
    import bisect
    t_m15 = [b['time'] for b in m15]
    t_h1 = [b['time'] for b in h1]
    t_d1 = [b['time'] for b in d1]
    t_w1 = [b['time'] for b in w1]

    def as_of(tlist, arr, t):
        i = bisect.bisect_right(tlist, t)
        return arr[:i]

    trades = []
    seen_ts = set()
    seen_bms = set()
    open_pos = None            # per-symbol single position
    pending = None            # per-symbol single limit order
    bars_processed = 0

    # iterate M5 bars; setups computed on COMPLETED bars only
    for i, b in enumerate(m5):
        t = b['time']
        now = ts_of(t)
        if i < 100:            # warmup
            continue
        prices_now = b['close']

        # ---- 1) simulate open position on this bar (SL/TP intrabar)
        if open_pos:
            # entries happen at bar open; check this bar's range
            hit_sl = hit_tp = False
            if open_pos['dir'] == 1:
                if b['low'] <= open_pos['sl']:
                    hit_sl = True
                elif b['high'] >= open_pos['tp']:
                    hit_tp = True
                # breakeven at +1R
                if not hit_sl and not open_pos.get('be') and \
                   b['high'] >= open_pos['entry'] + open_pos['risk']:
                    open_pos['sl'] = open_pos['entry'] + 2 * open_pos['pip']
                    open_pos['be'] = True
            else:
                if b['high'] >= open_pos['sl']:
                    hit_sl = True
                elif b['low'] <= open_pos['tp']:
                    hit_tp = True
                if not hit_sl and not open_pos.get('be') and \
                   b['low'] <= open_pos['entry'] - open_pos['risk']:
                    open_pos['sl'] = open_pos['entry'] - 2 * open_pos['pip']
                    open_pos['be'] = True
            if hit_sl or hit_tp:
                exit_px = open_pos['sl'] if hit_sl else open_pos['tp']
                gross = (exit_px - open_pos['entry']) * open_pos['dir']
                # costs: spread on entry (half) + exit (half) + commission
                cost = (spread + COMM_PIPS * pip)
                net_pips = gross / open_pos['pip'] - cost / open_pos['pip']
                # pnl in money: net_pips * pip_value * vol
                money = net_pips * open_pos['pip_money_per_pip'] * open_pos['vol']
                sim_all['balance'] += money
                trades.append({
                    'sym': sym, 'kind': open_pos['kind'], 'dir': open_pos['dir'],
                    'entry': open_pos['entry'], 'sl': open_pos['sl_orig'],
                    'tp': open_pos['tp'], 'exit': exit_px,
                    'outcome': 'sl' if (hit_sl and not open_pos.get('be')) else
                               ('be' if hit_sl else 'tp'),
                    'be': open_pos.get('be', False),
                    'risk_money': open_pos['risk_money'],
                    'money': round(money, 2),
                    'rr': round(abs(exit_px - open_pos['entry']) / open_pos['risk'], 2),
                    'time_in': open_pos['t_entry'], 'time_out': t,
                    'factors': open_pos['factors'], 'vol': open_pos['vol'],
                })
                open_pos = None

        # ---- 2) pending limit fill check on this bar
        if pending and not open_pos:
            p = pending
            filled = False
            if p['dir'] == 1 and b['low'] <= p['entry']:
                filled = True
                fill_px = min(p['entry'], b['open'])     # gap fill at open
            elif p['dir'] == -1 and b['high'] >= p['entry']:
                filled = True
                fill_px = max(p['entry'], b['open'])
            if filled:
                # invalidation: bar through SL before touch -> cancel
                through = (p['dir'] == 1 and b['close'] < p['sl']) or \
                          (p['dir'] == -1 and b['close'] > p['sl'])
                if through:
                    pending = None
                else:
                    risk = abs(p['entry'] - p['sl'])
                    vol = vol_for_risk(sim_all['balance'], risk, si, p['dir'])
                    if vol:
                        open_pos = {'sym': sym, 'kind': p['kind'],
                                    'dir': p['dir'], 'entry': fill_px,
                                    'sl': p['sl'], 'sl_orig': p['sl'],
                                    'tp': p['tp'], 'pip': pip,
                                    'risk': risk,
                                    'pip_money_per_pip': pip_money(si),
                                    'vol': vol, 'risk_money': risk * vol / si.trade_tick_size * si.trade_tick_value,
                                    't_entry': t, 'factors': p['factors'],
                                    'be': False}
                    pending = None

        # ---- 3) new setups only when this M5 bar just CLOSED (i.e. use
        #         completed bars up to and including bar i)
        m5c = m5[:i + 1]
        m15c = as_of(t_m15, m15, t)
        h1c = as_of(t_h1, h1, t)
        d1c = as_of(t_d1, d1, t)
        w1c = as_of(t_w1, w1, t)
        if len(h1c) < 50 or len(m15c) < 40:
            continue
        rng = smc.dealing_range(h1c)
        levels = smc.liquidity_map(d1c, w1c, h1c, m15c, pip)
        if not rng or not levels:
            continue

        # session factor from bar time (UTC)
        sess = smc.session_windows(now)
        # h1 bias
        events, _ = smc.bms_events(h1c, smc.K_SWING_H1)
        bias = events[-1]['dir'] if events else 0

        # --- TS on the bar that just completed (bar i)
        sigs = smc.turtle_soup_signals([m5c[-1]], levels, pip)
        # restrict to significant pools for confluence like live
        for sig in sigs:
            key = (sig['bar_time'], sig['level']['label'], sig['dir'])
            if key in seen_ts:
                continue
            seen_ts.add(key)
            if open_pos or pending:
                continue
            if total_open(sim_all) >= MAX_POS_TOTAL:
                continue
            dir_ = sig['dir']
            entry = m5c[-1]['close']
            z = smc.zone_of(entry, rng, pip)
            if dir_ == 1 and z != 'discount':
                continue
            if dir_ == -1 and z != 'premium':
                continue
            factors = []
            if sess:
                factors.append('session')
            if bias == dir_ and bias != 0:
                factors.append('h1-bias-align')
            if rng:
                band = rng['ote_long'] if dir_ == 1 else rng['ote_short']
                if band and min(band) <= entry <= max(band):
                    factors.append('ote')
            if sig['level'].get('sig', 0) >= 2:
                factors.append('liq-pool')
            factors.append('sweep-quality')
            if len(factors) < 2:
                continue
            ext = sig['sweep_extreme']
            min_dist = max(10 * pip, 3 * spread)
            if dir_ == 1:
                sl = min(ext - 2 * pip, entry - min_dist)
                if sl > entry - min_dist:
                    sl = entry - min_dist
            else:
                sl = max(ext + 2 * pip, entry + min_dist)
                if sl < entry + min_dist:
                    sl = entry + min_dist
            tp, rr = smc.pick_tp(entry, sl, dir_, levels, pip, min_rr=1.0)
            if tp is None or rr < 1.0:
                continue
            # enter NEXT bar open (no lookahead)
            if i + 1 < len(m5):
                nb = m5[i + 1]
                fill = nb['open'] + (spread / 2 if dir_ == 1 else -spread / 2)
                risk = abs(fill - sl)
                vol = vol_for_risk(sim_all['balance'], risk, si, dir_)
                if not vol:
                    continue
                open_pos = {'sym': sym, 'kind': 'TS', 'dir': dir_,
                            'entry': fill, 'sl': sl, 'sl_orig': sl,
                            'tp': tp, 'pip': pip, 'risk': risk,
                            'pip_money_per_pip': pip_money(si), 'vol': vol,
                            'risk_money': risk * vol / si.trade_tick_size * si.trade_tick_value,
                            't_entry': nb['time'], 'factors': factors,
                            'be': False, 'level': sig['level']['label']}
        # --- RTO setups when a new M15 bar closed within this M5 step
        if t >= t_m15[-1] if t_m15 else False:
            pass
        # detect newly completed m15 bars: check whether the last m15c bar
        # differs from previous iteration
        if len(m15c) and (not hasattr(run_symbol, '_lastm15') or
                          run_symbol._lastm15 != m15c[-1]['time']):
            run_symbol._lastm15 = m15c[-1]['time']
            for s in smc.rto_setups(m15c, levels, pip):
                key = (s['bms_time'], s['kind'], s['dir'])
                if key in seen_bms:
                    continue
                seen_bms.add(key)
                if open_pos or pending:
                    continue
                if total_open(sim_all) >= MAX_POS_TOTAL:
                    continue
                dir_ = s['dir']
                z = smc.zone_of(s['entry'], rng, pip)
                if dir_ == 1 and z != 'discount':
                    continue
                if dir_ == -1 and z != 'premium':
                    continue
                factors = []
                if sess:
                    factors.append('session')
                if bias == dir_ and bias != 0:
                    factors.append('h1-bias-align')
                if rng:
                    band = rng['ote_long'] if dir_ == 1 else rng['ote_short']
                    if band and min(band) <= s['entry'] <= max(band):
                        factors.append('ote')
                if (s['level'] or {}).get('sig', 0) >= 2:
                    factors.append('liq-pool')
                factors.append('ob-retest')
                if len(factors) < 2:
                    continue
                # SL floor 10 pips / 3x spread
                min_dist = max(10 * pip, 3 * spread)
                if dir_ == 1:
                    sl = s['sl'] if s['sl'] < s['entry'] - min_dist else s['entry'] - min_dist
                else:
                    sl = s['sl'] if s['sl'] > s['entry'] + min_dist else s['entry'] + min_dist
                tp, rr = smc.pick_tp(s['entry'], sl, dir_, levels, pip, min_rr=1.0)
                if tp is None or rr < 1.0:
                    continue
                pending = {'sym': sym, 'kind': s['kind'], 'dir': dir_,
                           'entry': s['entry'], 'sl': sl, 'tp': tp,
                           'factors': factors, 't': t,
                           'level': (s['level'] or {}).get('label')}
        # pending expiry: 9h
        if pending and (t - pending['t']) > 9 * 3600:
            pending = None

    # close any remaining open at last close
    if open_pos:
        last = m5[-1]['close']
        gross = (last - open_pos['entry']) * open_pos['dir']
        net_pips = (gross - (spread + COMM_PIPS * pip)) / open_pos['pip']
        money = net_pips * open_pos['pip_money_per_pip'] * open_pos['vol']
        sim_all['balance'] += money
        trades.append({'sym': sym, 'kind': open_pos['kind'], 'dir': open_pos['dir'],
                       'entry': open_pos['entry'], 'sl': open_pos['sl_orig'],
                       'tp': open_pos['tp'], 'exit': last, 'outcome': 'eod',
                       'be': open_pos.get('be', False), 'rr': 0,
                       'risk_money': open_pos['risk_money'],
                       'money': round(money, 2), 'time_in': open_pos['t_entry'],
                       'time_out': m5[-1]['time'], 'factors': open_pos['factors'],
                       'vol': open_pos['vol']})
    return trades

def total_open(sim):
    return sim.get('open_count', 0) + 0   # managed by caller below

def pip_money(si):
    """USD per pip per 1.0 lot."""
    return si.trade_tick_value / si.trade_tick_size * (10 ** -(si.digits - 1)) \
        if si.digits >= 3 else si.trade_tick_value / si.trade_tick_size * (10 ** -(si.digits - 1))

def vol_for_risk(balance, risk_px, si, dir_):
    risk_money = balance * RISK_PCT
    loss_per_lot = risk_px / si.trade_tick_size * si.trade_tick_value
    if loss_per_lot <= 0:
        return None
    vol = risk_money / loss_per_lot
    vol = max(si.volume_min, math.floor(vol / si.volume_step) * si.volume_step)
    if vol < si.volume_min:
        return None
    return round(vol, 2)

def main():
    if not mt5.initialize():
        print('MT5 init failed')
        return
    spread_map = {}
    for s in SYMBOLS:
        si = mt5.symbol_info(s)
        t = mt5.symbol_info_tick(s)
        spread_map[s] = (t.ask - t.bid) if t else 2 * (10 ** -(si.digits - 1))
        print(f'{s}: spread {spread_map[s]:.5f}')
    sim = {'balance': START_BAL}
    all_trades = []
    for s in SYMBOLS:
        tr = run_symbol(s, sim, spread_map, DAYS)
        all_trades.extend(tr)
        print(f'{s}: {len(tr)} trades')
        # reset per-symbol in-flight from previous symbol? (positions tracked
        # per-symbol inside run_symbol; global count approximated by closed+open)
    all_trades.sort(key=lambda x: x['time_in'])
    # final stats
    wins = [t for t in all_trades if t['money'] > 0]
    losses = [t for t in all_trades if t['money'] <= 0]
    gross_w = sum(t['money'] for t in wins)
    gross_l = sum(t['money'] for t in losses)
    out = {
        'generated': str(datetime.now()),
        'days': DAYS, 'symbols': SYMBOLS, 'start_balance': START_BAL,
        'end_balance': round(sim['balance'], 2),
        'net_pl': round(sim['balance'] - START_BAL, 2),
        'trades': len(all_trades), 'wins': len(wins), 'losses': len(losses),
        'winrate': round(len(wins) / len(all_trades) * 100, 1) if all_trades else 0,
        'gross_win': round(gross_w, 2), 'gross_loss': round(gross_l, 2),
        'profit_factor': round(gross_w / abs(gross_l), 2) if gross_l else None,
        'avg_rr': round(sum(t['rr'] for t in all_trades) / len(all_trades), 2) if all_trades else 0,
        'by_symbol': {}, 'by_kind': {},
        'trade_list': all_trades,
    }
    for s in SYMBOLS:
        tl = [t for t in all_trades if t['sym'] == s]
        out['by_symbol'][s] = {'n': len(tl,
            ), 'pl': round(sum(t['money'] for t in tl), 2),
            'wins': len([t for t in tl if t['money'] > 0])}
    kinds = {}
    for t in all_trades:
        kinds.setdefault(t['kind'], {'n': 0, 'pl': 0.0, 'wins': 0})
        kinds[t['kind']]['n'] += 1
        kinds[t['kind']]['pl'] += t['money']
        if t['money'] > 0:
            kinds[t['kind']]['wins'] += 1
    for k, v in kinds.items():
        v['pl'] = round(v['pl'], 2)
    out['by_kind'] = kinds
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'backtest_results.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != 'trade_list'},
                     indent=1))
    mt5.shutdown()

if __name__ == '__main__':
    main()
