"""Serves the backtest report (backtest_results.json) in the browser.

http://localhost:8766  - interactive equity chart, per-symbol / per-setup
breakdown, and the full trade list.
"""
import json, os, sys
from http.server import HTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'backtest_results.json')

def load():
    if not os.path.exists(RES):
        return None
    with open(RES, 'r', encoding='utf-8') as f:
        return json.load(f)

PAGE_HEAD = '''<!doctype html><html><head><meta charset="utf-8">
<title>Backtest - SMC Strategy (3 PDFs)</title>
<style>
 body { background:#0d1117; color:#c9d1d9; font-family:Segoe UI,Arial,sans-serif; margin:0; padding:18px; }
 h1 { font-size:20px; color:#58a6ff; margin:0 0 4px; }
 .sub { color:#8b949e; font-size:12px; margin-bottom:16px; }
 .grid { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin-bottom:14px; }
 .kpi { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:10px 12px; }
 .kpi .v { font-size:20px; font-weight:700; color:#f0f6fc; }
 .kpi .l { font-size:11px; color:#8b949e; }
 .panel { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px 14px; margin-top:12px; }
 .panel h2 { font-size:15px; margin:0 0 8px; color:#f0f6fc; }
 table { width:100%; border-collapse:collapse; font-size:12px; }
 th,td { padding:4px 8px; border-bottom:1px solid #21262d; text-align:left; }
 th { color:#8b949e; font-weight:600; }
 .pos { color:#3fb950; } .neg { color:#f85149; }
 canvas { width:100%; height:260px; }
 .filters { margin:6px 0; }
 select, button { background:#21262d; color:#c9d1d9; border:1px solid #30363d; border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer; }
 .note { font-size:11px; color:#8b949e; margin-top:6px; line-height:1.5; }
 .legend span { font-size:11px; margin-right:12px; color:#8b949e; }
</style></head><body>
<h1>Backtest &mdash; SMC Strategy Engine (your 3 PDFs, same rules as live)</h1>
<div class="sub" id="meta">loading...</div>
<div class="grid" id="kpis"></div>
<div class="panel"><h2>Equity curve (1% risk per trade, costs included)</h2>
 <canvas id="eq" width="1200" height="260"></canvas>
 <div class="legend"><span>TS = Turtle Soup</span><span>SH/SMS+BMS+RTO = structure-break order-block retest</span><span>Zone filter: longs in discount / shorts in premium (Fib 0.5)</span></div>
</div>
<div class="panel"><h2>Breakdown</h2>
 <div style="display:flex; gap:20px; flex-wrap:wrap">
  <table id="bysym"></table>
  <table id="bykind"></table>
  <table id="outcomes"></table>
 </div>
</div>
<div class="panel"><h2>Trades</h2>
 <div class="filters">
  <select id="f_sym"><option value="">all symbols</option></select>
  <select id="f_kind"><option value="">all setups</option></select>
  <select id="f_dir"><option value="">both directions</option><option value="1">longs</option><option value="-1">shorts</option></select>
 </div>
 <table id="trades"></table>
</div>
<div class="panel"><h2>Method &amp; caveats</h2><div class="note">
 Walk-forward replay of M5 bars, no lookahead: signals computed only on completed
 bars (M5/M15), TS entries at next-bar open, RTO entries via limit at the OB mean.<br>
 Costs modeled: live spread captured at run time per symbol + 0.5 pip round-trip
 commission. Breakeven SL move at +1R (same as live management).<br>
 Simplifications vs live: one position per symbol is enforced per-symbol
 (global 3-position cap approximated per-symbol), pending orders expire after 9h,
 and intrabar SL/TP ambiguity resolved pessimistically (SL first when both hit
 in one bar). Sessions/liquidity/H1 range are recomputed as-of each bar, exactly
 like the live watcher.<br>
 This is a demo-account strategy exercise, not investment advice.
</div></div>
<script>
const D = __DATA__;
function fmt2(n){ return (n>=0?'+':'') + Number(n).toFixed(2); }
function cls(n){ return n>0?'pos':(n<0?'neg':''); }
function ts(t){ return new Date(t*1000).toISOString().replace('T',' ').slice(0,16); }
document.getElementById('meta').textContent =
 `${D.days} days (${D.symbols.join(', ')})  •  ${D.generated}  •  start $${D.start_balance} → end $${D.end_balance}`;
const k = [
 ['Net P/L', fmt2(D.net_pl), cls(D.net_pl)],
 ['Trades', D.trades, ''],
 ['Win rate', D.winrate + '%', ''],
 ['Gross win', '+' + D.gross_win, 'pos'],
 ['Gross loss', D.gross_loss, 'neg'],
 ['Profit factor', D.profit_factor ?? '-', ''],
];
document.getElementById('kpis').innerHTML = k.map(x =>
 `<div class="kpi"><div class="v ${x[2]}">${x[1]}</div><div class="l">${x[0]}</div></div>`).join('');

// equity curve
const tl = D.trade_list;
let eq = D.start_balance;
const pts = [{x:0, y:eq, t:tl[0]?tl[0].time_in:0}];
tl.forEach((t,i) => { eq += t.money; pts.push({x:i+1, y:eq, t:t.time_in}); });
(function(){
 const c = document.getElementById('eq'); const ctx = c.getContext('2d');
 const W = c.width = c.clientWidth * 2, H = c.height = 520;
 ctx.scale(1,1);
 const min = Math.min(...pts.map(p=>p.y)), max = Math.max(...pts.map(p=>p.y));
 const pad = 60, sx = (W - 2*pad) / Math.max(1, pts.length-1);
 const sy = (H - 2*pad) / Math.max(1e-9, max - min);
 ctx.strokeStyle = '#30363d'; ctx.fillStyle = '#8b949e'; ctx.font = '22px Segoe UI';
 // axes
 ctx.beginPath(); ctx.moveTo(pad, pad); ctx.lineTo(pad, H-pad); ctx.lineTo(W-pad, H-pad); ctx.stroke();
 for (let g = 0; g <= 4; g++) {
  const y = pad + g*(H-2*pad)/4;
  ctx.strokeStyle = '#21262d'; ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W-pad, y); ctx.stroke();
  ctx.fillText((max - g*(max-min)/4).toFixed(0), 8, y+8);
 }
 // line
 ctx.strokeStyle = D.net_pl >= 0 ? '#3fb950' : '#f85149'; ctx.lineWidth = 4;
 ctx.beginPath();
 pts.forEach((p,i) => { const x = pad + i*sx, y = pad + (max - p.y)*sy;
   i ? ctx.lineTo(x,y) : ctx.moveTo(x,y); });
 ctx.stroke();
 // start balance reference
 ctx.strokeStyle = '#58a6ff'; ctx.setLineDash([8,8]); ctx.lineWidth = 2;
 const y0 = pad + (max - D.start_balance)*sy;
 ctx.beginPath(); ctx.moveTo(pad, y0); ctx.lineTo(W-pad, y0); ctx.stroke(); ctx.setLineDash([]);
 ctx.fillStyle = '#58a6ff'; ctx.fillText('start $'+D.start_balance, W-pad-160, y0-10);
})();

function table(el, head, rows) {
 el.innerHTML = '<tr>' + head.map(h=>`<th>${h}</th>`).join('') + '</tr>' +
  rows.map(r => '<tr>' + r.map((c,i)=>`<td class="${typeof c==='string'&&c.startsWith('+')?'pos':typeof c==='string'&&c.startsWith('-')&&c.length>1&&!c.includes(' ')?'neg':''}">${c}</td>`).join('') + '</tr>').join('');
}
table(document.getElementById('bysym'), ['Symbol','Trades','Wins','P/L'],
 Object.entries(D.by_symbol).map(([s,v]) => [s, v.n, v.wins, fmt2(v.pl)]));
table(document.getElementById('bykind'), ['Setup','Trades','Wins','P/L'],
 Object.entries(D.by_kind).map(([s,v]) => [s, v.n, v.wins, fmt2(v.pl)]));
const outc = {};
tl.forEach(t => { const o = t.outcome + (t.be?' (BE)':''); outc[o] = outc[o] || {n:0, m:0}; outc[o].n++; outc[o].m += t.money; });
table(document.getElementById('outcomes'), ['Exit','Count','P/L'],
 Object.entries(outc).map(([s,v]) => [s, v.n, fmt2(v.m)]));

function renderTrades() {
 const fs = f_sym.value, fk = f_kind.value, fd = f_dir.value;
 const rows = tl.filter(t => (!fs || t.sym===fs) && (!fk || t.kind===fk) &&
   (!fd || String(t.dir)===fd));
 trades.innerHTML = '<tr><th>#</th><th>Symbol</th><th>Setup</th><th>Dir</th><th>Entry time</th><th>Entry</th><th>SL</th><th>TP</th><th>Exit</th><th>Result</th><th>R</th><th>P/L $</th><th>Vol</th></tr>' +
  rows.map((t,i) => `<tr><td>${i+1}</td><td>${t.sym}</td><td>${t.kind}</td>
   <td class="${t.dir==1?'pos':'neg'}">${t.dir==1?'LONG':'SHORT'}</td>
   <td>${ts(t.time_in)}</td><td>${(+t.entry).toFixed(5)}</td><td>${(+t.sl).toFixed(5)}</td><td>${(+t.tp).toFixed(5)}</td>
   <td>${(+t.exit).toFixed(5)}</td><td>${t.outcome}${t.be?' (BE)':''}</td><td>${t.rr}</td>
   <td class="${cls(t.money)}">${fmt2(t.money)}</td><td>${t.vol}</td></tr>`).join('');
}
[f_sym, f_kind, f_dir].forEach(s => s.onchange = renderTrades);
f_sym.innerHTML += [...new Set(tl.map(t=>t.sym))].map(s=>`<option>${s}</option>`).join('');
f_kind.innerHTML += [...new Set(tl.map(t=>t.kind))].map(s=>`<option>${s}</option>`).join('');
renderTrades();
</script></body></html>'''

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        d = load()
        if d is None:
            body = ('<h2 style="font-family:Segoe UI">Backtest still running... '
                    'results file not ready yet. Refresh in a minute.</h2>').encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(body)
            return
        body = PAGE_HEAD.replace('__DATA__', json.dumps(d)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == '__main__':
    print('backtest report on http://localhost:8766')
    HTTPServer(('127.0.0.1', 8766), H).serve_forever()
