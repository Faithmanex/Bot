"""Backtest Boss BOS+CHoCH trend-continuation vs Limit+Confirmation.

M15 trend (LH+LL / HH+HL), M5 BOS in trend direction, pullback,
CHoCH through pullback HL/LH, enter next M1 open WITH trend.
SL beyond pullback extreme. TP 2R and 3R variants, both with
50% partial at +1R and remainder to breakeven.
$1,000 start, $25 risk, one trade at a time. Backtest only.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from currency.modules.bos_choch_trend import find_signals, simulate_partial
from currency.unified_trading import prep_data

OUT = os.path.expanduser(
    "~/workspace/your_files/bot-project/bos-choch-trend-2026-12-18")
PREV = os.path.expanduser(
    "~/workspace/your_files/bot-project/limit-confirmation-2026-12-18/"
    "results.json")
SYMBOLS = ["Volatility 100 (1s) Index", "Volatility 75 (1s) Index",
           "Volatility 50 (1s) Index", "Boom 500 Index"]
VERIFIED_SPREAD = {"Volatility 100 (1s) Index": 0.93}


def breakdown(taken, period_mid):
    out = {}
    if len(taken):
        out["Direction"] = {
            str(k): {"trades": int(len(g)),
                     "net_r": round(float(g["PnL_R"].sum()), 2)}
            for k, g in taken.groupby("Direction")}
        for label, g in (("first_half", taken[taken.EntryTime <= period_mid]),
                         ("second_half", taken[taken.EntryTime > period_mid])):
            out[label] = {"trades": int(len(g)),
                          "net_r": round(float(g["PnL_R"].sum()), 2)}
    return out


def chart_trade(symbol, m5, t, path):
    """Clean single-panel candlestick, Lightweight-Charts style."""
    entry_t, exit_t = pd.Timestamp(t.EntryTime), pd.Timestamp(t.ExitTime)
    seg = m5[(m5.index >= entry_t - pd.Timedelta(hours=6)) &
             (m5.index <= exit_t + pd.Timedelta(hours=2))]
    if len(seg) < 10:
        seg = m5.iloc[max(0, m5.index.searchsorted(entry_t) - 72):
                      m5.index.searchsorted(entry_t) + 72]
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#131722"); ax.set_facecolor("#131722")
    width = pd.Timedelta(minutes=3.5)
    for ts, r in seg.iterrows():
        color = "#26a69a" if r.Close >= r.Open else "#ef5350"
        ax.plot([ts, ts], [r.Low, r.High], color=color, lw=1)
        ax.add_patch(Rectangle(
            (ts - width / 2, min(r.Open, r.Close)), width,
            max(abs(r.Close - r.Open), 1e-9), facecolor=color,
            edgecolor=color))
    risk = abs(t.Entry - t.Stop_Loss)
    one_r = t.Entry + risk if t.Direction == "BUY" else t.Entry - risk
    for price, color, label in (
            (t.Entry, "#2962ff", f"ENTRY {t.Entry:.2f}"),
            (t.Stop_Loss, "#ef5350", f"SL {t.Stop_Loss:.2f}"),
            (one_r, "#ff9800", f"1R partial+BE {one_r:.2f}"),
            (t.Take_Profit, "#26a69a", f"TP {t.Take_Profit:.2f}"),
            (t.ChochLevel, "#ab47bc", f"CHoCH {t.ChochLevel:.2f}"),
            (t.BosLevel, "#78909c", f"BOS {t.BosLevel:.2f}")):
        ax.axhline(price, color=color, ls="--", lw=1.1)
        ax.text(seg.index[0], price, label + " ", color=color,
                fontsize=9, va="bottom", ha="left", fontweight="bold")
    ax.axvline(entry_t, color="#2962ff", lw=1)
    ax.axvline(exit_t, color="#ff9800", lw=1)
    ax.set_title(f"{symbol} M5 {t.Direction} BOS+CHoCH -> {t.Result} "
                 f"({t.PnL_R:+.2f}R)  entry {entry_t}",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="#d1d4dc")
    for s in ax.spines.values():
        s.set_color("#2a2e39")
    ax.grid(color="#2a2e39", lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def lightweight_html(symbol, m5, t, path):
    entry_t = pd.Timestamp(t.EntryTime)
    seg = m5[(m5.index >= entry_t - pd.Timedelta(hours=8)) &
             (m5.index <= pd.Timestamp(t.ExitTime) + pd.Timedelta(hours=2))]
    candles = [{"time": int(ts.timestamp()), "open": float(r.Open),
                "high": float(r.High), "low": float(r.Low),
                "close": float(r.Close)} for ts, r in seg.iterrows()]
    risk = abs(t.Entry - t.Stop_Loss)
    one_r = t.Entry + risk if t.Direction == "BUY" else t.Entry - risk
    lines = [(t.Entry, "#2962ff", "ENTRY"), (t.Stop_Loss, "#ef5350", "SL"),
             (one_r, "#ff9800", "1R partial+BE"),
             (t.Take_Profit, "#26a69a", "TP"),
             (t.ChochLevel, "#ab47bc", "CHoCH"),
             (t.BosLevel, "#78909c", "BOS")]
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>{symbol} BOS+CHoCH</title>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>body{{background:#131722;color:#d1d4dc;font-family:sans-serif}}</style>
</head><body><h3>{symbol} M5 {t.Direction} BOS+CHoCH -&gt; {t.Result} ({t.PnL_R:+.2f}R)</h3>
<div id="c" style="height:560px"></div><script>
const chart=LightweightCharts.createChart(document.getElementById('c'),
{{layout:{{background:{{color:'#131722'}},textColor:'#d1d4dc'}},
grid:{{vertLines:{{color:'#2a2e39'}},horzLines:{{color:'#2a2e39'}}}},
timeScale:{{timeVisible:true}}}});
const s=chart.addCandlestickSeries();
s.setData({json.dumps(candles)});
{''.join(f"s.createPriceLine({{price:{p},color:'{c}',lineStyle:2,title:'{label} {p:.2f}'}});" for p, c, label in lines)}
s.setMarkers([
{{time:{int(pd.Timestamp(t.BosTime).timestamp())},position:'aboveBar',color:'#78909c',shape:'arrowDown',text:'BOS'}},
{{time:{int(pd.Timestamp(t.ChochTime).timestamp())},position:'aboveBar',color:'#ab47bc',shape:'arrowDown',text:'CHoCH'}},
{{time:{int(entry_t.timestamp())},position:'belowBar',color:'#2962ff',shape:'arrowUp',text:'ENTRY {t.Direction}'}},
{{time:{int(pd.Timestamp(t.ExitTime).timestamp())},position:'aboveBar',color:'#ff9800',shape:'circle',text:'{t.Result}'}}]);
chart.timeScale().fitContent();
</script></body></html>"""
    with open(path, "w") as f:
        f.write(html)
    return path


def main():
    os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)
    prev = {}
    if os.path.exists(PREV):
        with open(PREV) as f:
            prev = json.load(f)
    report = {}
    fig, axes = plt.subplots(len(SYMBOLS), 1,
                             figsize=(12, 3 * len(SYMBOLS)), squeeze=False)
    for ax, symbol in zip(axes[:, 0], SYMBOLS):
        m15, m5, m1 = (prep_data(symbol, tf) for tf in ("M15", "M5", "M1"))
        m5 = m5[m5.index >= m1.index[0]]
        spread = VERIFIED_SPREAD.get(
            symbol, round(0.0002 * float(m1["Close"].median()), 3))
        signals = find_signals(m15, m5, m1, rr=2.0, spread_pts=spread)
        mid = m1.index[0] + (m1.index[-1] - m1.index[0]) / 2
        entry = {"period": [str(m1.index[0]), str(m1.index[-1])],
                 "spread_pts": spread,
                 "spread_verified": symbol in VERIFIED_SPREAD,
                 "signals": int(len(signals))}
        if symbol in prev:
            entry["previous_limit_confirmation_3r"] = {
                k: prev[symbol]["limit_confirmation"].get(k)
                for k in ("trades", "win_pct", "net_r", "final_balance",
                          "max_drawdown")}
        slug = symbol.replace(" ", "_")
        charts = []
        for rr in (2.0, 3.0):
            taken, summary = simulate_partial(
                signals, m1, rr=rr, spread_pts=spread)
            entry[f"bos_choch_{int(rr)}r_partial_be"] = {
                **summary, **breakdown(taken, mid)}
            taken.to_csv(os.path.join(
                OUT, f"trades_{int(rr)}r_{slug}.csv"), index=False)
            if len(taken):
                ax.plot(taken["ExitTime"], taken["Balance"],
                        label=f"BOS+CHoCH {int(rr)}R partial+BE")
            if rr == 2.0 and len(taken):
                sample = pd.concat([
                    taken[taken.Result == "TP"].head(2),
                    taken[taken.Result == "BE"].head(1),
                    taken[taken.Result == "SL"].head(1)])
                for i, t in enumerate(sample.itertuples()):
                    p = os.path.join(
                        OUT, "charts",
                        f"{slug}_{i}_{t.Direction}_{t.Result}.png")
                    charts.append(chart_trade(symbol, m5, t, p))
                    if symbol.startswith("Volatility 100") and i == 0:
                        charts.append(lightweight_html(
                            symbol, m5, t, os.path.join(
                                OUT, "charts",
                                "V100_BOS_CHoCH_lightweight.html")))
        entry["sample_charts"] = charts
        report[symbol] = entry
        ax.axhline(1000, color="grey", lw=0.8)
        ax.set_title(f"{symbol} equity ($1,000, $25 risk, one at a time)")
        ax.legend(fontsize=8)
        print(symbol, json.dumps(entry, default=str), flush=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equity-curves.png"), dpi=110)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
