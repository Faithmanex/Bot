"""Backtest Limit+Confirmation vs old take-on-limit.

Zones: every strategy on M15 marks entry/invalidation only.
Old: enter at zone limit on touch, original SL, TP fixed 3R.
New: M5+M1 CHoCH, pullback holds pre-CHoCH extreme, continuation
entry, SL beyond pullback extreme, TP fixed 3R.
One trade at a time, $1,000 start, $25 risk. Backtest only.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from currency.modules.limit_confirmation import (collect_zones,
                                                 confirm_zones, simulate)
from currency.modules.strategy import Strategy
from currency.unified_trading import clean_data, detect_pivot_points, prep_data

OUT = os.path.expanduser(
    "~/workspace/your_files/bot-project/limit-confirmation-2026-12-18")
SYMBOLS = ["Volatility 100 (1s) Index", "Volatility 75 (1s) Index",
           "Volatility 50 (1s) Index", "Boom 500 Index"]
# V100(1s) 0.93pts = verified MT5 spread 2026-12-16; others are
# labelled scenarios (0.02% of median price), not measured spreads.
VERIFIED_SPREAD = {"Volatility 100 (1s) Index": 0.93}


def old_trades(zones, df, rr=3.0, spread_pts=0.0):
    high, low, idx = df["High"].to_numpy(), df["Low"].to_numpy(), df.index
    rows = []
    for z in zones.itertuples():
        entry, sl = float(z.Entry), float(z.Stop_Loss)
        is_buy = sl < entry
        start = idx.searchsorted(pd.Timestamp(z.Occurence), side="right")
        deadline = pd.Timestamp(z.Occurence) + pd.Timedelta(hours=24)
        for pos in range(start, len(df)):
            if idx[pos] > deadline:
                break
            if (is_buy and low[pos] <= sl) or (not is_buy and high[pos] >= sl):
                break
            if (is_buy and low[pos] + spread_pts <= entry) or \
                    (not is_buy and high[pos] >= entry):
                fill = entry + (spread_pts if is_buy else 0.0)
                risk = abs(fill - sl)
                rows.append({
                    "Occurence": z.Occurence, "Source": z.Source,
                    "Direction": "BUY" if is_buy else "SELL",
                    "Zone": entry, "EntryTime": idx[pos], "Entry": fill,
                    "Stop_Loss": sl,
                    "Take_Profit": fill + rr * risk if is_buy else fill - rr * risk,
                })
                break
    return pd.DataFrame(rows)


def breakdown(taken):
    out = {}
    if len(taken):
        for key in ("Direction", "Source"):
            out[key] = {
                str(k): {"trades": int(len(g)),
                         "net_r": round(float(g["PnL_R"].sum()), 2),
                         "win_pct": round(100 * (g["Result"] == "TP").mean(), 1)}
                for k, g in taken.groupby(key)}
        mid = taken["EntryTime"].min() + (taken["EntryTime"].max()
                                          - taken["EntryTime"].min()) / 2
        for label, g in (("first_half", taken[taken.EntryTime <= mid]),
                         ("second_half", taken[taken.EntryTime > mid])):
            out[label] = {"trades": int(len(g)),
                          "net_r": round(float(g["PnL_R"].sum()), 2)}
    return out


def chart_samples(symbol, df, taken, n=3):
    wins = taken[taken.Result == "TP"].head(2)
    losses = taken[taken.Result == "SL"].head(1)
    sample = pd.concat([wins, losses]).head(n)
    paths = []
    for i, t in enumerate(sample.itertuples()):
        pos = df.index.searchsorted(pd.Timestamp(t.EntryTime))
        lo, hi = max(0, pos - 120), min(len(df), pos + 240)
        seg = df.iloc[lo:hi]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(seg.index, seg["Close"], lw=0.8, color="#333")
        for price, color, label in ((t.Entry, "blue", "Entry"),
                                    (t.Stop_Loss, "red", "SL"),
                                    (t.Take_Profit, "green", "TP 3R")):
            ax.axhline(price, color=color, ls="--", lw=1, label=label)
        ax.axvline(pd.Timestamp(t.EntryTime), color="blue", lw=1)
        ax.axvline(pd.Timestamp(t.ExitTime), color="purple", lw=1)
        ax.set_title(f"{symbol} {t.Direction} {t.Source} -> {t.Result} "
                     f"({t.PnL_R:+.1f}R) entry {t.EntryTime}")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = os.path.join(
            OUT, f"sample_{symbol.replace(' ', '_')}_{i}_{t.Result}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {}
    fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 3 * len(SYMBOLS)),
                             squeeze=False)
    for ax, symbol in zip(axes[:, 0], SYMBOLS):
        m1_path = os.path.join("history_data", f"{symbol}_data_M1.csv")
        if not os.path.exists(m1_path):
            report[symbol] = {"error": "no M1 data"}
            continue
        m15 = prep_data(symbol, "M15")
        clean_data(m15, symbol, timeframe="M15")
        detect_pivot_points(m15, symbol, timeframe="M15")
        m5 = prep_data(symbol, "M5")
        m1 = prep_data(symbol, "M1")
        spread = VERIFIED_SPREAD.get(
            symbol, round(0.0002 * float(m1["Close"].median()), 3))
        strat = Strategy(m15, symbol=symbol, timeframe="M15")
        zones = collect_zones(strat, rr=3.0)
        zones = zones[(zones.Occurence >= m1.index[0]) &
                      (zones.Occurence <= m1.index[-1])].reset_index(drop=True)
        confirmed, stats = confirm_zones(
            zones, {"M5": m5, "M1": m1}, rr=3.0, spread_pts=spread)
        old = old_trades(zones, m1, spread_pts=spread)
        new_taken, new_sum = simulate(confirmed, m1, spread_pts=spread)
        old_taken, old_sum = simulate(old, m1, spread_pts=spread)
        report[symbol] = {
            "period": [str(m1.index[0]), str(m1.index[-1])],
            "spread_pts": spread,
            "spread_verified": symbol in VERIFIED_SPREAD,
            "zone_stats": stats,
            "old_take_on_limit": {**old_sum, **breakdown(old_taken)},
            "limit_confirmation": {**new_sum, **breakdown(new_taken)},
        }
        slug = symbol.replace(" ", "_")
        new_taken.to_csv(os.path.join(OUT, f"trades_new_{slug}.csv"),
                         index=False)
        old_taken.to_csv(os.path.join(OUT, f"trades_old_{slug}.csv"),
                         index=False)
        report[symbol]["sample_charts"] = chart_samples(symbol, m1, new_taken)
        for taken, label in ((old_taken, "old take-on-limit"),
                             (new_taken, "Limit+Confirmation")):
            if len(taken):
                ax.plot(taken["ExitTime"], taken["Balance"], label=label)
        ax.axhline(1000, color="grey", lw=0.8)
        ax.set_title(f"{symbol} equity ($1,000 start, $25 risk, one at a time)")
        ax.legend(fontsize=8)
        print(symbol, json.dumps(report[symbol], default=str), flush=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equity-curves.png"), dpi=110)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
