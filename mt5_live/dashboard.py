"""Live dashboard server for the MT5 demo trading session.

Shows, per symbol: price, H1 dealing range (RH/RL/EQ) with discount /
premium zone, current session (PDF clock UTC+2), the liquidity map nearest
levels, active setups, our positions/orders (magic 20260910), the trade
timeline from trade_log.jsonl, and account equity. Auto-refreshes every 10s.

Run:  python mt5_live/dashboard.py   ->  http://localhost:8765
"""
import json, os, sys, html
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ROOT))
LOG = os.path.join(ROOT, 'trade_log.jsonl')
REPORT = os.path.join(ROOT, 'session_end_report.txt')

SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY']
MAGIC = 20260910

import MetaTrader5 as mt5
import smc

def mt5_snapshot():
    if not mt5.initialize():
        return None
    out = {'ok': True, 'symbols': {}}
    acc = mt5.account_info()
    if acc:
        out['account'] = {'login': acc.login, 'balance': acc.balance,
                          'equity': acc.equity, 'margin_free': acc.margin_free,
                          'profit': acc.profit, 'server': acc.server}
    pos = mt5.positions_get() or []
    out['positions'] = [{'symbol': p.symbol, 'dir': 'BUY' if p.type == 0 else 'SELL',
                         'volume': p.volume, 'open': p.price_open,
                         'sl': p.sl, 'tp': p.tp, 'profit': p.profit,
                         'magic': p.magic, 'ticket': p.ticket,
                         'time': datetime.fromtimestamp(p.time).strftime('%H:%M:%S'),
                         'comment': p.comment} for p in pos]
    orders = mt5.orders_get() or []
    out['orders'] = [{'symbol': o.symbol,
                      'type': 'BUY_LIMIT' if o.type == 2 else 'SELL_LIMIT' if o.type == 3 else o.type,
                      'volume': o.volume_current, 'price': o.price_open,
                      'sl': o.sl, 'tp': o.tp, 'magic': o.magic,
                      'ticket': o.ticket,
                      'comment': o.comment} for o in orders]
    for sym in SYMBOLS:
        si = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if not si or not tick:
            continue
        pip = 10 ** -(si.digits - 1)
        def fetch(tf, n):
            r = mt5.copy_rates_from_pos(sym, tf, 0, n)
            if r is None or len(r) == 0:
                return []
            bars = [{'time': int(x['time']), 'open': float(x['open']),
                     'high': float(x['high']), 'low': float(x['low']),
                     'close': float(x['close'])} for x in r]
            return bars[1:]
        d1 = fetch(mt5.TIMEFRAME_D1, 80)
        w1 = fetch(mt5.TIMEFRAME_W1, 60)
        h1 = fetch(mt5.TIMEFRAME_H1, 400)
        m15 = fetch(mt5.TIMEFRAME_M15, 400)
        rng = smc.dealing_range(h1) if len(h1) > 30 else None
        levels = smc.liquidity_map(d1, w1, h1, m15, pip) if d1 and h1 and m15 else []
        price = tick.bid
        above = sorted([L for L in levels if L['price'] > price], key=lambda L: L['price'])[:4]
        below = sorted([L for L in levels if L['price'] < price], key=lambda L: -L['price'])[:4]
        zone = smc.zone_of(price, rng, pip) if rng else '?'
        events, _ = smc.bms_events(h1, smc.K_SWING_H1) if len(h1) > 30 else ([], None)
        bias = events[-1]['dir'] if events else 0
        bias_age = len(h1) - 1 - events[-1]['idx'] if events else None
        out['symbols'][sym] = {
            'price': price, 'spread_pips': (tick.ask - tick.bid) / pip,
            'digits': si.digits, 'zone': zone,
            'rng': {k: rng[k] for k in ('rh', 'rl', 'eq')} if rng else None,
            'ote_long': rng['ote_long'] if rng else None,
            'ote_short': rng['ote_short'] if rng else None,
            'above': above, 'below': below,
            'h1_bias': 'BULLISH' if bias == 1 else 'BEARISH' if bias == -1 else '-',
            'bias_age_h': round(bias_age, 1) if bias_age is not None else None,
        }
    mt5.shutdown()
    return out

def log_events(maxn=400):
    if not os.path.exists(LOG):
        return []
    with open(LOG, 'r', encoding='utf-8') as f:
        lines = f.readlines()[-maxn:]
    ev = []
    for ln in reversed(lines):
        try:
            ev.append(json.loads(ln))
        except Exception:
            pass
    return ev

def fmt(n, d=5):
    try:
        return f'{n:.{d}f}'
    except Exception:
        return str(n)

PAGE = '''<!doctype html><html><head><meta charset="utf-8">
<title>SMC Live Session - Deriv Demo</title>
<style>
 body { background:#0d1117; color:#c9d1d9; font-family:Segoe UI,Arial,sans-serif;
        margin:0; padding:18px; }
 h1 { font-size:20px; color:#58a6ff; margin:0 0 4px; }
 .sub { color:#8b949e; font-size:12px; margin-bottom:14px; }
 .grid { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
 .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px 14px; }
 .card h2 { font-size:15px; margin:0 0 8px; color:#f0f6fc; }
 .row { display:flex; justify-content:space-between; font-size:13px; padding:2px 0; }
 .row b { color:#f0f6fc; }
 .zone-discount { color:#3fb950; font-weight:700; }
 .zone-premium  { color:#f85149; font-weight:700; }
 .zone-eq       { color:#d29922; font-weight:700; }
 .bar { height:10px; background:#21262d; border-radius:5px; position:relative; margin:6px 0 10px; }
 .bar .fill { position:absolute; top:0; bottom:0; border-radius:5px; background:linear-gradient(90deg,#1f6feb,#58a6ff); }
 .bar .lbl { position:absolute; font-size:9px; color:#8b949e; top:-13px; }
 .tbl { width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }
 .tbl th,.tbl td { padding:4px 6px; border-bottom:1px solid #21262d; text-align:left; }
 .tbl th { color:#8b949e; font-weight:600; }
 .pos { background:#161b22; border:1px solid #30363d; border-radius:10px;
        padding:12px 14px; margin-top:14px; }
 .buy { color:#3fb950; font-weight:700; } .sell { color:#f85149; font-weight:700; }
 .tl { list-style:none; padding:0; margin:0; font-size:11px; font-family:Consolas,monospace; }
 .tl li { padding:3px 6px; border-left:2px solid #30363d; margin:2px 0; background:#161b22; }
 .tl .t { color:#8b949e; } .ok { color:#3fb950; } .rej { color:#d29922; } .err { color:#f85149; }
 .top { display:flex; gap:14px; align-items:flex-start; }
 .acc { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:10px 14px; min-width:240px; }
 .clock { font-size:22px; color:#58a6ff; font-weight:700; }
 .flash { animation: f 1s; } @keyframes f { from { background:#1f6feb33; } }
</style></head><body>
<div class="top">
 <div style="flex:1">
  <h1>SMC Live Session &mdash; Deriv Demo</h1>
  <div class="sub">Wade FX Market Structure + Turtle Soup / SH+SMS+BMS+RTO &bull;
  Discount&amp;Premium zones (Fib 0.5) &bull; Top-down H1&rarr;M15/M5 &bull; magic 20260910 &bull;
  risk 1% / trade &bull; stop 17:00 local</div>
 </div>
 <div class="acc">
  <div class="clock" id="clock">--:--:--</div>
  <div class="row"><span>Balance</span><b id="bal">-</b></div>
  <div class="row"><span>Equity</span><b id="eq">-</b></div>
  <div class="row"><span>Floating P/L</span><b id="fl">-</b></div>
 </div>
</div>
<div class="grid" id="symbols"></div>
<div class="pos"><h2>Positions &amp; Orders (all magics shown; ours = 20260910)</h2>
 <table class="tbl" id="pos"></table></div>
<div class="pos"><h2>Session timeline (newest first)</h2><ul class="tl" id="tl"></ul></div>
<script>
let first = true;
async function tick() {
 try {
  const r = await fetch('/api'); const d = await r.json();
  document.getElementById('clock').textContent = new Date().toLocaleTimeString() + '  |  ' + (d.sessions||[]).join(' ');
  if (d.account) {
   document.getElementById('bal').textContent = d.account.balance.toFixed(2) + ' USD';
   document.getElementById('eq').textContent = d.account.equity.toFixed(2) + ' USD';
   document.getElementById('fl').textContent = (d.account.profit>=0?'+':'') + d.account.profit.toFixed(2) + ' USD';
  }
  // symbols
  let sh = '';
  for (const [s, v] of Object.entries(d.symbols)) {
   const dg = v.digits, pr = v.price.toFixed(dg);
   const pos = v.rng ? Math.max(0, Math.min(1, (v.price - v.rng.rl) / (v.rng.rh - v.rng.rl))) : 0.5;
   let lvA = v.above.map(L => `<div class="row"><span>${L.label} (${L.sig>=3?'HTF pool':L.sig>=2?'H1':'M15'})</span><b>${L.price.toFixed(dg)}</b></div>`).join('');
   let lvB = v.below.map(L => `<div class="row"><span>${L.label} (${L.sig>=3?'HTF pool':L.sig>=2?'H1':'M15'})</span><b>${L.price.toFixed(dg)}</b></div>`).join('');
   sh += `<div class="card"><h2>${s}</h2>
    <div class="row"><span>Price</span><b>${pr}</b></div>
    <div class="row"><span>Spread</span><b>${v.spread_pips.toFixed(1)} p</b></div>
    <div class="row"><span>H1 bias (BMS)</span><b>${v.h1_bias} ${v.bias_age_h!=null?'('+v.bias_age_h+' bars)':''}</b></div>
    <div class="row"><span>Zone (D&amp;P)</span><b class="zone-${v.zone}">${(v.zone||'?').toUpperCase()}</b></div>
    <div class="bar"><div class="fill" style="left:0;width:${(pos*100).toFixed(1)}%"></div>
      <span class="lbl" style="left:0">RL ${v.rng?v.rng.rl.toFixed(dg):'-'}</span>
      <span class="lbl" style="left:calc(50% - 30px)">EQ ${v.rng?v.rng.eq.toFixed(dg):'-'}</span>
      <span class="lbl" style="right:0">RH ${v.rng?v.rng.rh.toFixed(dg):'-'}</span></div>
    <div style="font-size:11px;color:#8b949e;margin:6px 0 2px">Liquidity below (SSL pools)</div>${lvB}
    <div style="font-size:11px;color:#8b949e;margin:8px 0 2px">Liquidity above (BSL pools)</div>${lvA}
   </div>`;
  }
  document.getElementById('symbols').innerHTML = sh;
  // positions
  let ph = '<tr><th>Kind</th><th>Sym</th><th>Dir</th><th>Vol</th><th>Price</th><th>SL</th><th>TP</th><th>P/L</th><th>Magic</th><th>Comment</th></tr>';
  (d.orders||[]).forEach(o => ph += `<tr><td>Pending ${o.type}</td><td>${o.symbol}</td><td>${o.type[0]=='B'?'<span class=buy>BUY</span>':'<span class=sell>SELL</span>'}</td><td>${o.volume}</td><td>${o.price}</td><td>${o.sl}</td><td>${o.tp}</td><td>-</td><td>${o.magic}</td><td>${o.comment||''}</td></tr>`);
  (d.positions||[]).forEach(p => ph += `<tr><td>Position</td><td>${p.symbol}</td><td class="${p.dir=='BUY'?'buy':'sell'}">${p.dir}</td><td>${p.volume}</td><td>${p.open}</td><td>${p.sl}</td><td>${p.tp}</td><td style="color:${p.profit>=0?'#3fb950':'#f85149'}">${p.profit.toFixed(2)}</td><td>${p.magic}</td><td>${p.comment||''}</td></tr>`);
  if (!(d.orders||[]).length && !(d.positions||[]).length) ph += '<tr><td colspan=10>No open positions or pending orders</td></tr>';
  document.getElementById('pos').innerHTML = ph;
  // timeline
  let th = '';
  (d.events||[]).slice(0,60).forEach(e => {
   let cls = e.type==='reject' ? 'rej' : (e.ok===false||e.type==='ERROR') ? 'err' : 'ok';
   let txt = '';
   if (e.type==='status') { txt = `status ${e.symbol} ${e.price} zone=${e.zone}`; cls='t'; }
   else if (e.type==='rto_pending') txt = `RTO PENDING ${e.symbol} ${e.dir==1?'BUY':'SELL'} vol=${e.volume} entry=${(+e.entry).toFixed(5)} sl=${(+e.sl).toFixed(5)} tp=${(+e.tp).toFixed(5)} rr=${e.rr} [${(e.factors||[]).join(', ')}]` + (e.ok?' ✔':' ✘ retcode '+e.retcode);
   else if (e.type==='ts_trade') txt = `TURTLE SOUP ${e.symbol} ${e.dir==1?'BUY':'SELL'} vol=${e.volume} sweep=${e.level} (${e.sweep_depth_pips}p) entry=${e.entry} sl=${e.sl} tp=${e.tp} rr=${e.rr}` + (e.ok?' ✔':' ✘');
   else if (e.type==='reject') txt = `reject ${e.symbol} ${e.setup||''} dir=${e.dir==1?'long':'short'}: ${e.reason}`;
   else if (e.type==='breakeven') txt = `breakeven ${e.symbol} #${e.ticket} sl=${e.new_sl}`;
   else if (e.type==='close') txt = `close ${e.symbol} #${e.ticket} @${e.price} pl=${e.profit_at_close} (${e.reason})`;
   else if (e.type==='stale_cancel') txt = `cancel stale pending ${e.symbol} #${e.ticket}`;
   else if (e.type==='session_start') txt = `session start | balance ${e.balance} | stop ${e.stop_at_local}`;
   else if (e.type==='session_end') txt = `SESSION END | balance ${e.balance} closed=${e.closed_trades} pl=${e.realized_pl}`;
   else txt = JSON.stringify(e).slice(0,140);
   th += `<li class="${cls}"><span class="t">${e.t||''}</span> ${txt}</li>`;
  });
  document.getElementById('tl').innerHTML = th;
 } catch (err) { console.error(err); }
 first = false;
}
tick(); setInterval(tick, 10000);
</script></body></html>'''

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path.startswith('/api'):
            try:
                snap = mt5_snapshot()
                snap = snap or {'ok': False}
            except Exception as ex:
                snap = {'ok': False, 'err': str(ex)}
            snap['events'] = log_events()
            snap['sessions'] = smc.session_windows(datetime.now(timezone.utc))
            body = json.dumps(snap, default=str).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

if __name__ == '__main__':
    port = 8765
    print(f'dashboard on http://localhost:{port}')
    HTTPServer(('127.0.0.1', port), H).serve_forever()
