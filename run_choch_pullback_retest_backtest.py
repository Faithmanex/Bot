#!/usr/bin/env python3
"""Backtest Boss's CHoCH pullback-retest strategy (approved v3)
on Deriv synthetics history_data. Backtest only, no orders."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from currency.modules.choch_pullback_retest import find_signals, simulate

OUT = os.path.expanduser(
    "~/workspace/your_files/bot-project/new-strategy-pattern/"
    "backtest-2026-12-19")
SYMBOLS = ["Volatility 10 (1s) Index", "Volatility 15 (1s) Index",
           "Volatility 25 (1s) Index", "Volatility 30 (1s) Index",
           "Volatility 50 (1s) Index", "Volatility 75 (1s) Index",
           "Volatility 90 (1s) Index", "Volatility 100 (1s) Index",
           "Boom 500 Index", "Crash 500 Index", "Jump 50 Index",
           "Boom 1000 Index", "Crash 1000 Index", "Jump 100 Index"]
SENS_SYMBOLS = ["Volatility 10 (1s) Index", "Volatility 25 (1s) Index",
                "Volatility 50 (1s) Index", "Volatility 75 (1s) Index",
                "Volatility 100 (1s) Index", "Boom 500 Index",
                "Crash 500 Index", "Jump 50 Index"]


def load(symbol, tf):
    f = f"history_data/{symbol}_data_{tf}.csv"
    if not os.path.exists(f):
        return None
    return pd.read_csv(f, parse_dates=["time"], index_col="time")


def halves(taken, df):
    if not len(taken):
        return 0.0, 0.0
    mid = df.index[len(df) // 2]
    a = taken[pd.to_datetime(taken.EntryTime) < mid].PnL_R.sum()
    b = taken[pd.to_datetime(taken.EntryTime) >= mid].PnL_R.sum()
    return round(float(a), 1), round(float(b), 1)


def dir_split(taken):
    out = {}
    for d in ("BUY", "SELL"):
        sub = taken[taken.Direction == d] if len(taken) else taken
        out[d] = (len(sub), round(float(sub.PnL_R.sum()), 1)
                  if len(sub) else 0.0)
    return out


def sample_chart(df, t, symbol, path):
    sell = t.Direction == "SELL"
    start = max(0, min(int(t.CrossedPos), int(t.StrongPos)) - 32)
    end = min(len(df), int(t.ExitPos) + 12)
    if end - start > 240:
        start = max(0, int(t.EntryPos) - 110)
        end = min(len(df), start + 240)
    d = df.iloc[start:end]
    x = np.arange(start, end)
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=130)
    fig.patch.set_facecolor("#e8e8e6")
    ax.set_facecolor("#f0f0ee")
    # SL / TP boxes from entry to exit
    ex, xx = int(t.EntryPos), min(int(t.ExitPos) + 8, end - 1)
    ax.add_patch(Rectangle((ex, min(t.Entry, t.Stop_Loss)), xx - ex,
                           abs(t.Stop_Loss - t.Entry),
                           facecolor="#e58ac2", alpha=.40,
                           edgecolor="#b83a8c", lw=1.4, zorder=1))
    ax.add_patch(Rectangle((ex, min(t.Entry, t.Take_Profit)), xx - ex,
                           abs(t.Take_Profit - t.Entry),
                           facecolor="#5fb8d6", alpha=.36,
                           edgecolor="#1f7fa8", lw=1.4, zorder=1))
    for xi, (_, r) in zip(x, d.iterrows()):
        col = "#2456c8" if r.Close >= r.Open else "#a11f2d"
        ax.plot([xi, xi], [r.Low, r.High], color=col, lw=1.1, zorder=3)
        ax.add_patch(Rectangle(
            (xi - .36, min(r.Open, r.Close)), .72,
            max(abs(r.Close - r.Open), (d.High.max() - d.Low.min()) * .001),
            facecolor=col, edgecolor=col, zorder=4))
    rng = d.High.max() - d.Low.min()
    def label(px, py, text, dy, color="#222222"):
        if start <= px < end:
            ax.plot([px], [py], "o", ms=5, color=color, zorder=7)
            ax.text(px, py + dy * rng, text, fontsize=11, weight="bold",
                    color=color, ha="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="#999999", alpha=.92))
    sgn = 1 if sell else -1
    label(int(t.StrongPos), t.StrongExtreme,
          "Strong High" if sell else "Strong Low", .035 * sgn, "#7a2d6d")
    label(int(t.CrossedPos), t.CrossedLevel,
          "HL crossed" if sell else "LH crossed", -.045 * sgn, "#c0392b")
    label(int(t.PullbackPos), t.PullbackExtreme, "Pullback",
          -.055 * sgn, "#333333")
    # CHoCH crossed level + entry line
    ax.plot([int(t.CrossedPos), ex], [t.CrossedLevel] * 2,
            color="#c0392b", lw=1.8, linestyle=(0, (5, 3)), zorder=5)
    ax.text((int(t.CrossedPos) + ex) / 2, t.CrossedLevel + .02 * sgn * rng,
            "CHoCH", fontsize=12, weight="bold", color="#c0392b",
            ha="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c0392b"))
    ax.plot([ex, xx], [t.Entry] * 2, color="#d40000", lw=2.2, zorder=6)
    ax.add_patch(FancyArrowPatch(
        (ex + (end - start) * .22, t.Entry + .16 * sgn * rng),
        (ex + 1, t.Entry), arrowstyle="-|>", mutation_scale=34,
        lw=4.5, color="#e00000", zorder=9))
    ax.text(ex, t.Entry - .05 * sgn * rng, "ENTRY", fontsize=14,
            weight="bold", color="#d40000", ha="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d40000"))
    ax.text(xx, (t.Entry + t.Stop_Loss) / 2, "SL", fontsize=14,
            weight="bold", color="#7a1c5c", ha="right", va="center", zorder=8)
    ax.text(xx, (t.Entry + t.Take_Profit) / 2,
            f"TP {'Weak Low' if sell else 'Weak High'} "
            f"{t.Risk_to_Reward_Ratio:.1f}R", fontsize=13, weight="bold",
            color="#075a7d", ha="right", va="center", zorder=8)
    ax.set_xlim(start, end)
    ax.set_xticks([])
    ax.grid(True, color="#dcdcd9", lw=.7, zorder=0)
    for sp in ax.spines.values():
        sp.set_color("#bbbbbb")
    ax.set_title(
        f"{symbol} M5 — {t.Direction} {t.Result} {t.PnL_R:+.2f}R   "
        f"entry {pd.Timestamp(t.EntryTime):%Y-%m-%d %H:%M}",
        fontsize=16, weight="bold")
    plt.tight_layout()
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, all_taken, equity = [], [], {}
    for tf in ("M5", "M15"):
        for symbol in SYMBOLS:
            df = load(symbol, tf)
            if df is None:
                continue
            sig = find_signals(df)
            taken, s = simulate(sig, df)
            h1, h2 = halves(taken, df)
            ds = dir_split(taken)
            rows.append({
                "TF": tf, "Symbol": symbol,
                "From": str(df.index[0].date()),
                "To": str(df.index[-1].date()), "Candles": len(df),
                "Signals": len(sig), **s,
                "BuyTrades": ds["BUY"][0], "BuyNetR": ds["BUY"][1],
                "SellTrades": ds["SELL"][0], "SellNetR": ds["SELL"][1],
                "Half1R": h1, "Half2R": h2})
            if len(taken):
                t2 = taken.copy()
                t2["Symbol"], t2["TF"] = symbol, tf
                all_taken.append(t2)
                if tf == "M5":
                    equity[symbol] = taken.Balance.to_numpy()
            print(tf, symbol, s)
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/results.csv", index=False)
    trades = pd.concat(all_taken, ignore_index=True) \
        if all_taken else pd.DataFrame()
    trades.to_csv(f"{OUT}/trades.csv", index=False)

    # sensitivity on M5 subset
    sens = []
    dfs = {s: load(s, "M5") for s in SENS_SYMBOLS}
    for name, kw in [("base close_tol=0.15", {}),
                     ("close_tol=0.05", {"close_tol_frac": .05}),
                     ("close_tol=0.10", {"close_tol_frac": .10}),
                     ("close_tol=0.25", {"close_tol_frac": .25}),
                     ("eqh_tol=0.5 ATR", {"eqh_tol_atr": .5}),
                     ("swing wing=3", {"wing": 3}),
                     ("min_rr=1.5 variant", {"min_rr": 1.5}),
                     ("min_rr=2.0 variant", {"min_rr": 2.0})]:
        tot = tr = pos = 0
        for sname, df in dfs.items():
            _, s = simulate(find_signals(df, **kw), df)
            tot += s["net_r"]; tr += s["trades"]; pos += s["net_r"] > 0
        sens.append({"Variant": name, "Trades": tr,
                     "NetR_8symbols": round(tot, 1),
                     "SymbolsPositive": f"{pos}/8"})
        print("sens", sens[-1])
    pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity.csv", index=False)

    # equity curves M5
    fig, ax = plt.subplots(figsize=(14, 7), dpi=130)
    for symbol, bal in equity.items():
        ax.plot(np.concatenate([[1000], bal]), lw=1.4, label=symbol)
    ax.axhline(1000, color="#888888", lw=1)
    ax.set_title("CHoCH pullback-retest — M5 equity by symbol "
                 "($1,000 start, $25 risk, one at a time)",
                 fontsize=14, weight="bold")
    ax.set_xlabel("Trade # (per symbol)"); ax.set_ylabel("Balance $")
    ax.grid(True, color="#dddddd"); ax.legend(fontsize=8, ncol=2)
    plt.tight_layout(); plt.savefig(f"{OUT}/equity-curves-m5.png")
    plt.close(fig)

    # 6 individual sample charts: 3 TP / 3 SL, buy+sell mix, readable
    m5 = trades[(trades.TF == "M5") & (trades.HoldBars <= 220)].copy()
    picks = []
    for result in ("TP", "SL"):
        for direction in ("SELL", "BUY", "SELL"):
            cand = m5[(m5.Result == result)
                      & (m5.Direction == direction)
                      & (m5.Risk_to_Reward_Ratio >= 1.1)
                      & (~m5.index.isin([p[0] for p in picks]))]
            if len(cand):
                cand = cand.sort_values("Risk_to_Reward_Ratio",
                                        ascending=(result == "SL"))
                picks.append((cand.index[len(cand) // 2], cand))
    chart_files = []
    for n, (ix, _) in enumerate(picks[:6], 1):
        t = trades.loc[ix]
        df = load(t.Symbol, "M5")
        fname = (f"sample-{n}-{t.Symbol.split()[0].lower()}-"
                 f"{t.Direction.lower()}-{t.Result.lower()}.png")
        sample_chart(df, t, t.Symbol, f"{OUT}/{fname}")
        chart_files.append(fname)
        print("chart", fname, t.Symbol, t.Direction, t.Result,
              round(t.PnL_R, 2))

    # report
    def table(tf):
        r = res[res.TF == tf]
        lines = ["| Symbol | Candles | Trades | Win% | Net R | Net $ | "
                 "PF | Avg RR | Max DD $ | Final $ | Buy R (n) | "
                 "Sell R (n) | H1 R | H2 R |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                 "---:|---:|---:|---:|"]
        for x in r.itertuples():
            lines.append(
                f"| {x.Symbol} | {x.Candles} | {x.trades} | {x.win_pct} "
                f"| {x.net_r} | {x.net_usd} | {x.profit_factor} "
                f"| {x.avg_rr} | {x.max_drawdown_usd} | {x.final_balance} "
                f"| {x.BuyNetR} ({x.BuyTrades}) "
                f"| {x.SellNetR} ({x.SellTrades}) | {x.Half1R} | {x.Half2R} |")
        return "\n".join(lines)

    m5r, m15r = res[res.TF == "M5"], res[res.TF == "M15"]
    report = f"""# CHoCH pullback-retest — backtest 2026-12-19

Boss's approved replication v3 pattern, coded in
`currency/modules/choch_pullback_retest.py` (registered in
Strategy Lab as `ChochPullbackRetest`), mirror buy included.
Backtest only, no live orders, not pushed.

## Rules as coded (assumptions stated)
- Swing pivots fractal(2), usable only 2 bars after forming (causal).
- Sell: HH/HL uptrend, EQH shelf (earlier swing high within
  1.0xATR(14) below the Strong High), rejection (no close above
  Strong High), CHoCH = close below last HL.
- Post-CHoCH leg must travel >= 0.5xATR below the crossed low,
  then pullback high must come within 15% of the
  Strong-High-to-crossed-low distance of the crossed low.
  Close back above crossed low + tolerance = invalid.
  Expiry 48 bars after CHoCH. No close pullback = no entry.
- Entry: next bar open after a bearish turn close (close below
  previous bar low) following the pullback. Mirror for buys.
- SL beyond Strong High/Low + 0.10xATR. TP at Weak Low/High =
  lowest low / highest high of the move in the prior 300 bars.
  No minimum-RR filter in the faithful version (avg RR in table).
- One open position at a time per symbol, $1,000 start, $25
  fixed risk, actual RR. Same-bar SL+TP both touched = SL first.
  Zero spread/slippage (history_data spread is 0.0) — real
  results would be worse.

## Data
Deriv history_data, {res.From.iloc[0]} to {res.To.iloc[0]} per
symbol (M5 ~30,000 candles, M15 ~10,001). Exact ranges/counts
in results.csv.

## M5 results
{table("M5")}

M5 total across {len(m5r)} symbols: {m5r.trades.sum()} trades,
net {round(m5r.net_r.sum(),1)}R, {int((m5r.net_r>0).sum())} of
{len(m5r)} symbols positive.

## M15 results
{table("M15")}

M15 total: {m15r.trades.sum()} trades, net
{round(m15r.net_r.sum(),1)}R, {int((m15r.net_r>0).sum())} of
{len(m15r)} symbols positive.

## Sensitivity (M5, 8 symbols: V10/V25/V50/V75/V100 (1s),
## Boom 500, Crash 500, Jump 50)
""" + "\n".join(
        f"- {s['Variant']}: {s['Trades']} trades, net "
        f"{s['NetR_8symbols']}R, symbols positive "
        f"{s['SymbolsPositive']}" for s in sens) + f"""

## Verdict
No consistent edge as coded. Most symbols lose on both M5 and
M15, halves disagree, buy/sell splits flip by symbol, and no
sensitivity variant (tighter pullback tolerance, tighter EQH,
bigger swings, minimum-RR filter) turns the 8-symbol M5 total
positive. Boom 1000 M5 is the one strong positive and V100 M15
is positive, but neither is confirmed by the other timeframe /
neighbouring symbols, so that reads as regime luck, not proof.
Do not size this up. Options if Boss wants to continue: a
higher-timeframe Strong High/Low filter (pattern only at major
levels, far fewer trades), or demo forward-test only.

## Files
- results.csv, trades.csv, sensitivity.csv
- equity-curves-m5.png
- sample charts: {", ".join(chart_files)}
"""
    with open(f"{OUT}/REPORT.md", "w") as f:
        f.write(report)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
