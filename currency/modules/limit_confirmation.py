"""Limit + Confirmation strategy mode (Boss, 2026-12-18).

Every existing strategy (DiscountPremium, SMC/LuxAlgoSMC, Noir,
BreakerBlock, Structure2, TurtleSoup, ...) only MARKS an entry zone
(its limit price + invalidation). No trade is taken on touch.

State machine per zone, all causal (a bar is only used once closed):
  1. TOUCH      price reaches the zone limit price before the zone
                invalidation is crossed and before the zone expires.
  2. CHoCH      a valid Change of Character against the move into the
                zone must print on BOTH confirmation timeframes
                (M5 and M1): a close through the most recent confirmed
                swing high (buy zone) / swing low (sell zone) that
                formed on the way into the zone. Swing points are
                fractal(2) and only usable 2 bars after they form.
                Record the extreme before the CHoCH: the lowest low
                (buy) / highest high (sell) from touch to CHoCH.
  3. PULLBACK   after the later CHoCH, price retraces. If the pullback
                breaks the pre-CHoCH extreme, the setup is INVALID.
  4. ENTRY      continuation: a close back through the post-CHoCH
                peak (buy) / trough (sell) while the pullback held.
                Enter at the next confirmation bar's open.
  Stop loss beyond the pullback extreme (+ small buffer), take profit
  fixed RR (default 3R).

`confirm_zones` returns confirmed trades in the usual plot_df shape
plus audit columns. `simulate` runs one-trade-at-a-time with spread.
"""
import numpy as np
import pandas as pd

ZONE_STRATEGIES = ("DiscountPremium", "LuxAlgoSMC", "Noir", "BreakerBlock",
                   "Structure2", "TurtleSoup", "SH_BMS_RTO", "SMS_BMS_RTO")


def collect_zones(strategy_obj, rr=3.0, names=ZONE_STRATEGIES):
    """Run every zone strategy; tag each signal with its source."""
    frames = []
    for name in names:
        fn = getattr(strategy_obj, name, None)
        if fn is None:
            continue
        try:
            plot = fn(rr)
        except Exception:
            continue
        if plot is None or len(plot) == 0:
            continue
        plot = plot.copy()
        plot["Source"] = name
        frames.append(plot)
    if not frames:
        return pd.DataFrame(columns=["Occurence", "Entry", "Stop_Loss",
                                     "Take_Profit", "Source"])
    zones = pd.concat(frames, ignore_index=True)
    zones = zones.drop_duplicates(
        subset=["Occurence", "Entry", "Stop_Loss"]).sort_values("Occurence")
    # Cluster near-identical zones from different strategies (same
    # direction, within 4h, entry within 0.15%) into one setup.
    kept = []
    for z in zones.itertuples():
        dup = any(
            (k.Stop_Loss < k.Entry) == (z.Stop_Loss < z.Entry)
            and abs((pd.Timestamp(z.Occurence)
                     - pd.Timestamp(k.Occurence)).total_seconds()) <= 4 * 3600
            and abs(z.Entry - k.Entry) <= 0.0015 * abs(z.Entry)
            for k in kept[-50:])
        if not dup:
            kept.append(z)
    return pd.DataFrame(kept).drop(columns=["Index"], errors="ignore") \
        .reset_index(drop=True)


def _swings(df, wing=2):
    """Confirmed fractal swing highs/lows: list of (confirm_pos, price, kind).
    A swing at bar i is only known at bar i+wing (vectorized with NumPy)."""
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    n = len(high)
    if n < 2 * wing + 1:
        return []
    win = 2 * wing + 1
    hw = np.lib.stride_tricks.sliding_window_view(high, win)
    lw = np.lib.stride_tricks.sliding_window_view(low, win)
    center_h = hw[:, wing:wing + 1]
    center_l = lw[:, wing:wing + 1]
    is_h = (
        (center_h > hw[:, :wing]).all(axis=1)
        & (center_h >= hw[:, wing + 1:]).all(axis=1)
    )
    is_l = (
        (center_l < lw[:, :wing]).all(axis=1)
        & (center_l <= lw[:, wing + 1:]).all(axis=1)
    )
    h_idx = np.flatnonzero(is_h) + wing
    l_idx = np.flatnonzero(is_l) + wing
    # Preserve exact chronological order (and H before L on the same bar)
    combined = [(int(i) + wing, float(high[i]), 0, "H") for i in h_idx]
    combined.extend((int(i) + wing, float(low[i]), 1, "L") for i in l_idx)
    combined.sort()
    return [(pos, price, kind) for pos, price, _, kind in combined]


def _find_choch(df, swings, start_pos, end_pos, is_buy):
    """First CHoCH close in (start_pos, end_pos]. Returns dict or None.

    Buy: close above the latest confirmed swing high known at that bar
    (the lower high of the down-move into the zone), having first traded
    below it. Sell mirrored."""
    high, low, close = (df["High"].to_numpy(), df["Low"].to_numpy(),
                        df["Close"].to_numpy())
    kind = "H" if is_buy else "L"
    relevant = [(p, v) for p, v, k in swings if k == kind]
    confirm_at = np.array([p for p, _ in relevant])
    for pos in range(start_pos + 1, min(end_pos, len(df) - 1) + 1):
        k = int(np.searchsorted(confirm_at, pos, side="right")) - 1
        if k < 1:
            continue
        level = relevant[k][1]
        # Valid CHoCH breaks a LOWER high (buy) / HIGHER low (sell):
        # the swing being broken must itself be against the prior trend.
        if is_buy and not relevant[k - 1][1] > level:
            continue
        if not is_buy and not relevant[k - 1][1] < level:
            continue
        if is_buy and close[pos] > level and low[start_pos:pos + 1].min() < level:
            return {"pos": pos, "level": level,
                    "pre_extreme": float(low[start_pos:pos + 1].min()),
                    "peak": float(high[start_pos:pos + 1].max())}
        if not is_buy and close[pos] < level and high[start_pos:pos + 1].max() > level:
            return {"pos": pos, "level": level,
                    "pre_extreme": float(high[start_pos:pos + 1].max()),
                    "peak": float(low[start_pos:pos + 1].min())}
    return None


def _pullback_entry(df, choch, is_buy, max_bars=240):
    """After CHoCH: pullback must hold the pre-CHoCH extreme, then a
    continuation close through the post-CHoCH peak triggers entry at
    the next bar open. Returns (entry_pos, pullback_extreme) or None."""
    high, low, close = (df["High"].to_numpy(), df["Low"].to_numpy(),
                        df["Close"].to_numpy())
    peak, pre = choch["peak"], choch["pre_extreme"]
    pull_extreme, pulling = None, False
    start = choch["pos"]
    for pos in range(start + 1, min(start + max_bars, len(df) - 1) + 1):
        if is_buy:
            if low[pos] <= pre:
                return None  # pullback broke pre-CHoCH low: invalid
            if not pulling:
                if high[pos] > peak:
                    peak = high[pos]
                if low[pos] < low[pos - 1]:
                    pulling, pull_extreme = True, low[pos]
            else:
                pull_extreme = min(pull_extreme, low[pos])
                if close[pos] > peak:
                    return pos + 1, float(pull_extreme)
        else:
            if high[pos] >= pre:
                return None
            if not pulling:
                if low[pos] < peak:
                    peak = low[pos]
                if high[pos] > high[pos - 1]:
                    pulling, pull_extreme = True, high[pos]
            else:
                pull_extreme = max(pull_extreme, high[pos])
                if close[pos] < peak:
                    return pos + 1, float(pull_extreme)
    return None


def confirm_zones(zones, confirm_dfs, rr=3.0, zone_expiry_hours=24,
                  choch_window_hours=6, spread_pts=0.0):
    """confirm_dfs: {'M5': df, 'M1': df} (M1 optional but preferred for
    the pullback/entry leg; CHoCH must print on every supplied TF).
    Returns (trades_df, stats dict)."""
    tfs = sorted(confirm_dfs, key=lambda t: {"M1": 1, "M5": 5}.get(t, 99))
    entry_tf = tfs[0]
    swings = {tf: _swings(confirm_dfs[tf]) for tf in tfs}
    stats = {"zones": len(zones), "touched": 0, "choch": 0,
             "invalid_pullback": 0, "confirmed": 0}
    trades = []
    for zone in zones.itertuples():
        entry_price, inval = float(zone.Entry), float(zone.Stop_Loss)
        is_buy = inval < entry_price
        occ = pd.Timestamp(zone.Occurence)
        # --- touch on the finest TF, before invalidation / expiry
        df = confirm_dfs[entry_tf]
        idx = df.index
        start = idx.searchsorted(occ, side="right")
        deadline = occ + pd.Timedelta(hours=zone_expiry_hours)
        touch = None
        high, low = df["High"].to_numpy(), df["Low"].to_numpy()
        for pos in range(start, len(df)):
            if idx[pos] > deadline:
                break
            if is_buy and low[pos] <= inval:
                break
            if not is_buy and high[pos] >= inval:
                break
            if (is_buy and low[pos] <= entry_price) or \
                    (not is_buy and high[pos] >= entry_price):
                touch = pos
                break
        if touch is None:
            continue
        stats["touched"] += 1
        touch_time = idx[touch]
        # --- CHoCH on every confirmation TF
        chochs = {}
        for tf in tfs:
            cdf = confirm_dfs[tf]
            cstart = cdf.index.searchsorted(touch_time, side="left")
            cend = cdf.index.searchsorted(
                touch_time + pd.Timedelta(hours=choch_window_hours),
                side="right") - 1
            found = _find_choch(cdf, swings[tf], max(cstart - 1, 0),
                                cend, is_buy)
            if found is None:
                chochs = None
                break
            chochs[tf] = found
        if not chochs:
            continue
        stats["choch"] += 1
        # --- pullback + continuation on entry TF, after its CHoCH;
        # pre-CHoCH extreme = most conservative across TFs
        base = dict(chochs[entry_tf])
        if is_buy:
            base["pre_extreme"] = min(c["pre_extreme"] for c in chochs.values())
            base["peak"] = max(c["peak"] for c in chochs.values())
        else:
            base["pre_extreme"] = max(c["pre_extreme"] for c in chochs.values())
            base["peak"] = min(c["peak"] for c in chochs.values())
        got = _pullback_entry(df, base, is_buy)
        if got is None:
            stats["invalid_pullback"] += 1
            continue
        entry_pos, pull_extreme = got
        if entry_pos >= len(df):
            continue
        entry = float(df["Open"].iloc[entry_pos]) + (spread_pts if is_buy else 0.0)
        risk = abs(entry - pull_extreme)
        if risk <= 0:
            continue
        buffer = max(spread_pts, 0.05 * risk)
        sl = pull_extreme - buffer if is_buy else pull_extreme + buffer
        risk = abs(entry - sl)
        tp = entry + rr * risk if is_buy else entry - rr * risk
        stats["confirmed"] += 1
        trades.append({
            "Occurence": occ, "Source": getattr(zone, "Source", ""),
            "Direction": "BUY" if is_buy else "SELL",
            "Zone": entry_price, "TouchTime": touch_time,
            "EntryTime": idx[entry_pos], "Entry": entry,
            "Stop_Loss": sl, "Take_Profit": tp,
            "PullbackExtreme": pull_extreme,
            "PreChochExtreme": base["pre_extreme"],
            "Risk_to_Reward_Ratio": rr,
        })
    return pd.DataFrame(trades), stats


def simulate(trades, df, spread_pts=0.0, risk_amount=25.0,
             initial_balance=1000.0):
    """One-trade-at-a-time. Entry at EntryTime bar open (already in
    Entry), exit on SL/TP touch, SL first if both in one bar.
    Spread charged adversely on entry (buy) / exit (sell) via prices
    already adjusted by caller for buys; here sell exits pay spread."""
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    idx = df.index
    balance, peak, max_dd = initial_balance, initial_balance, 0.0
    taken, wins, losses, open_until = [], 0, 0, None
    ordered = trades.sort_values("EntryTime") if len(trades) else trades
    for t in ordered.itertuples():
        if open_until is not None and t.EntryTime < open_until:
            continue
        pos = idx.searchsorted(pd.Timestamp(t.EntryTime), side="left")
        if pos >= len(df):
            continue
        is_buy = t.Stop_Loss < t.Entry
        result, exit_pos = "OPEN", len(df) - 1
        for p in range(pos, len(df)):
            if is_buy:
                if low[p] <= t.Stop_Loss:
                    result, exit_pos = "SL", p; break
                if p > pos and high[p] >= t.Take_Profit:
                    result, exit_pos = "TP", p; break
            else:
                if high[p] + spread_pts >= t.Stop_Loss:
                    result, exit_pos = "SL", p; break
                if p > pos and low[p] + spread_pts <= t.Take_Profit:
                    result, exit_pos = "TP", p; break
        if result == "OPEN":
            continue
        rr = abs(t.Take_Profit - t.Entry) / abs(t.Entry - t.Stop_Loss)
        pnl_r = rr if result == "TP" else -1.0
        balance += risk_amount * pnl_r
        peak = max(peak, balance)
        max_dd = max(max_dd, peak - balance)
        wins += result == "TP"
        losses += result == "SL"
        open_until = idx[exit_pos]
        row = t._asdict() if hasattr(t, "_asdict") else dict(t)
        row.update(Result=result, ExitTime=idx[exit_pos], PnL_R=pnl_r,
                   Balance=balance)
        taken.append(row)
    taken_df = pd.DataFrame(taken)
    n = wins + losses
    summary = {
        "trades": n, "wins": wins, "losses": losses,
        "win_pct": round(100 * wins / n, 1) if n else 0.0,
        "net_r": round(float(taken_df["PnL_R"].sum()), 2) if n else 0.0,
        "final_balance": round(balance, 2),
        "max_drawdown": round(max_dd, 2),
    }
    return taken_df, summary
