"""Backtest K.D W&M style vs previous strategies.

Zone-first (M15 order block), wait for price, M5 CHoCH confirmation,
no confirmation/no entry/no chase, invalidation beyond zone = 1R,
ladder 25%@1R+BE / 25%@2R / 30%@3R / 20% runner to 5R.
A1 full $25 risk, non-A1 half. Also A1-only variant.
$1,000 start, one trade at a time. Backtest/demo only.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from currency.modules.kd_wm_strategy import find_signals, simulate_ladder
from currency.unified_trading import prep_data

OUT = os.path.expanduser(
    "~/workspace/your_files/bot-project/kd-wm-strategy")
PREV_BOS = os.path.expanduser(
    "~/workspace/your_files/bot-project/bos-choch-trend-2026-12-18/"
    "results.json")
SYMBOLS = ["Volatility 100 (1s) Index", "Volatility 75 (1s) Index",
           "Volatility 50 (1s) Index", "Boom 500 Index"]
VERIFIED_SPREAD = {"Volatility 100 (1s) Index": 0.93}


def breakdown(taken, mid):
    out = {}
    if len(taken):
        for key in ("Direction", "Grade"):
            out[key] = {str(k): {"trades": int(len(g)),
                                 "net_r_own": round(float(g.PnL_R.sum()), 2)}
                        for k, g in taken.groupby(key)}
        for label, g in (("first_half", taken[taken.EntryTime <= mid]),
                         ("second_half", taken[taken.EntryTime > mid])):
            out[label] = {"trades": int(len(g)),
                          "net_r_own": round(float(g.PnL_R.sum()), 2)}
    return out


def luxalgo_chart(symbol, m5, t, path):
    """LuxAlgo SMC style: light grey, blue/black candles, zone box,
    small labels, big green TP / red SL boxes right."""
    entry_t, exit_t = pd.Timestamp(t.EntryTime), pd.Timestamp(t.ExitTime)
    seg = m5[(m5.index >= entry_t - pd.Timedelta(hours=10)) &
             (m5.index <= exit_t + pd.Timedelta(hours=2))]
    if len(seg) < 20:
        c = m5.index.searchsorted(entry_t)
        seg = m5.iloc[max(0, c - 120):c + 120]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    fig.patch.set_facecolor("#e8e8e8"); ax.set_facecolor("#e8e8e8")
    width = pd.Timedelta(minutes=3.5)
    for ts, r in seg.iterrows():
        color = "#2962ff" if r.Close >= r.Open else "#131722"
        ax.plot([ts, ts], [r.Low, r.High], color=color, lw=0.9)
        ax.add_patch(Rectangle((ts - width / 2, min(r.Open, r.Close)),
                               width, max(abs(r.Close - r.Open), 1e-9),
                               facecolor=color, edgecolor=color))
    risk = abs(t.Entry - t.Stop_Loss)
    sgn = 1 if t.Direction == "BUY" else -1
    x0, x1 = seg.index[0], seg.index[-1]
    # zone box
    ax.axhspan(t.ZoneLo, t.ZoneHi,
               color="#2962ff" if sgn > 0 else "#e91e63", alpha=0.18)
    ax.text(x0, (t.ZoneHi + t.ZoneLo) / 2,
            " demand zone" if sgn > 0 else " supply zone",
            fontsize=9, color="#37474f", va="center", fontweight="bold")
    for price, color, label in (
            (t.Entry, "#131722", f"ENTRY {t.Entry:.2f}"),
            (t.ConfirmLevel, "#6a1b9a", f"CHoCH {t.ConfirmLevel:.2f}")):
        ax.axhline(price, color=color, ls="--", lw=1)
        ax.text(x0, price, " " + label, color=color, fontsize=9,
                va="bottom" if "ENTRY" in label else "top", fontweight="bold")
    for r_mult in (1, 2, 3, 5):
        p = t.Entry + sgn * r_mult * risk
        ax.axhline(p, color="#00897b", ls=":", lw=0.9)
        ax.text(x1, p, f" 1:{r_mult} ", color="#00695c", fontsize=9,
                va="center", fontweight="bold")
    # TP / SL boxes on right like TradingView position tool
    span = pd.Timedelta(hours=1.2)
    ax.add_patch(Rectangle((exit_t, min(t.Entry, t.Entry + sgn * 5 * risk)),
                           span, 5 * risk, facecolor="#26a69a", alpha=0.55))
    ax.add_patch(Rectangle((exit_t, min(t.Entry, t.Stop_Loss)),
                           span, risk, facecolor="#ef5350", alpha=0.55))
    ax.text(exit_t + span / 2, t.Entry + sgn * 2.5 * risk, "TP",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color="white")
    ax.text(exit_t + span / 2, (t.Entry + t.Stop_Loss) / 2, "SL",
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="white")
    ax.axvline(entry_t, color="#2962ff", lw=1.2)
    ax.set_title(f"{symbol} M5 {t.Direction} {t.Grade} zone+confirmation "
                 f"-> {t.Result} ({t.PnL_R:+.2f}R)  {entry_t}",
                 fontsize=12, fontweight="bold", color="#131722")
    ax.grid(color="#cfcfcf", lw=0.5)
    ax.tick_params(colors="#37474f")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)
    prev = json.load(open(PREV_BOS)) if os.path.exists(PREV_BOS) else {}
    report = {}
    fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 12),
                             squeeze=False)
    for ax, symbol in zip(axes[:, 0], SYMBOLS):
        m15, m5, m1 = (prep_data(symbol, tf) for tf in ("M15", "M5", "M1"))
        m5 = m5[m5.index >= m1.index[0]]
        spread = VERIFIED_SPREAD.get(
            symbol, round(0.0002 * float(m1["Close"].median()), 3))
        signals, stats = find_signals(m15, m5, m1, spread_pts=spread)
        mid = m1.index[0] + (m1.index[-1] - m1.index[0]) / 2
        entry = {"period": [str(m1.index[0]), str(m1.index[-1])],
                 "spread_pts": spread,
                 "spread_verified": symbol in VERIFIED_SPREAD,
                 "zone_stats": stats, "signals": int(len(signals))}
        if symbol in prev:
            entry["previous_bos_choch_2r_partial_be"] = {
                k: prev[symbol]["bos_choch_2r_partial_be"].get(k)
                for k in ("trades", "net_r", "final_balance",
                          "max_drawdown")}
            entry["previous_limit_confirmation_3r"] = \
                prev[symbol].get("previous_limit_confirmation_3r")
        slug = symbol.replace(" ", "_")
        for label, kwargs in (("kd_wm_all_graded", {}),
                              ("kd_wm_a1_only", {"a1_only": True})):
            taken, summary = simulate_ladder(
                signals, m1, spread_pts=spread, **kwargs)
            entry[label] = {**summary, **breakdown(taken, mid)}
            taken.to_csv(os.path.join(OUT, f"trades_{label}_{slug}.csv"),
                         index=False)
            if len(taken):
                ax.plot(taken.ExitTime, taken.Balance, label=label)
            if label == "kd_wm_all_graded" and len(taken):
                sample = pd.concat([
                    taken[taken.Result == "RUNNER_5R"].head(1),
                    taken[taken.StagesHit >= 3].head(1),
                    taken[taken.Result.str.startswith("BE")].head(1),
                    taken[taken.Result == "SL"].head(1)]).drop_duplicates(
                        subset=["EntryTime"])
                entry["sample_charts"] = [
                    luxalgo_chart(symbol, m5, t, os.path.join(
                        OUT, "charts",
                        f"{slug}_{i}_{t.Direction}_{t.Grade}_{t.Result}.png"))
                    for i, t in enumerate(sample.itertuples())]
        report[symbol] = entry
        ax.axhline(1000, color="grey", lw=0.8)
        ax.set_title(f"{symbol} equity ($1,000, A1 $25 / non-A1 $12.50 risk)")
        ax.legend(fontsize=8)
        print(symbol, json.dumps(entry, default=str), flush=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equity-curves.png"), dpi=110)
    json.dump(report, open(os.path.join(OUT, "results.json"), "w"),
              indent=2, default=str)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
