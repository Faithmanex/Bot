"""K.D W&M style strategy (Boss, locked in 2026-12-18).

Studied from Boss's pinned private Telegram community
"K.D W&M community" (23 Nov - 18 Dec 2026). His pattern:

  1. ZONE FIRST. Mark a higher-timeframe supply/demand zone
     ("Eyes on this"). Wait for price to come to the zone.
     No zone, no trade. No A1 setup, no trade -- preserve capital.
  2. CONFIRMATION SECOND. "No confirmation, no entry / No FOMO."
     Price reaching the zone is NOT an entry. A lower-timeframe
     confirmation (BOS/CHoCH in the zone's direction) must print
     first. If price leaves the zone without confirmation, the
     setup is deleted ("Delete order / Gone") -- never chase.
  3. INVALIDATION = 1R. Entry is market-now after confirmation;
     stop sits beyond the zone (his "Invalidation Price (SL)").
     That distance defines 1R. No fixed TP price is posted.
  4. MANAGEMENT LADDER (very consistent in the channel):
       1:1  secure capital (first partial + breakeven)
       1:2  close some profits
       1:3  close all major positions, hold the rest
       runner held for 1:5+ ("let your winners run")
     Losses are taken plain at -1R. Re-entry only with a FRESH
     zone/invalidation, never revenge on the same zone.
  5. SIZING. "A1 setup" = full size. Non-A1 = size SMALL.
     Quiet market / no A1 = stand aside.

Operationalisation here (all causal; bars used only once closed):
  * Zone: M15 order block -- last opposite candle before an M15
    close breaks a confirmed fractal(2) swing (BOS displacement).
    Demand zone (buy) / supply zone (sell). (M15 is the HTF proxy
    available in history_data; live, mark zones on H1/H4 and
    confirm on M3-M30 as he does.)
  * Wait: zone arms when price returns into it before invalidation
    (close beyond far edge) and before expiry (72h). A touch that
    runs through invalidation kills the zone.
  * Confirmation: M5 CHoCH in zone direction -- close through the
    latest confirmed swing against the move into the zone, within
    the confirmation window after touch. If price instead leaves
    the zone by more than one zone-height with no confirmation,
    the setup is deleted (no chase).
  * Entry next M1 open after the M5 confirmation close.
    SL beyond zone far edge + buffer = 1R.
  * Grade: A1 if (fresh first touch) + (M15 trend aligns) +
    (strong displacement that formed the zone) + (confirmation
    within 2h of touch): score >= 3 of 4. A1 risks full
    risk_amount; non-A1 risks half. A1-only mode also supported.
  * Ladder simulation on M1 path, one trade at a time:
    25% at 1R (+BE), 25% at 2R, 30% at 3R, 20% runner to 5R.
    Conservative same-bar ordering: stop/BE before target.

Backtest/demo only. Not proven; see backtest report.
"""
import numpy as np
import pandas as pd

from currency.modules.bos_choch_trend import _trend_series
from currency.modules.limit_confirmation import _find_choch, _swings

LADDER = ((1.0, 0.25), (2.0, 0.25), (3.0, 0.30), (5.0, 0.20))


def find_zones(m15, min_displacement_atr=0.5):
    """M15 order-block zones formed by BOS displacement.

    Returns list of dicts known at the BOS bar close."""
    swings = _swings(m15)
    o, h, l, c = (m15[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    idx = m15.index
    # ATR(14) causal
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)),
                                      np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    sh = [(p, v) for p, v, k in swings if k == "H"]
    sl = [(p, v) for p, v, k in swings if k == "L"]
    sh_pos = np.array([p for p, _ in sh]); sl_pos = np.array([p for p, _ in sl])
    zones, used = [], set()
    for pos in range(15, len(m15)):
        for is_buy, lst, poss in ((True, sh, sh_pos), (False, sl, sl_pos)):
            k = int(np.searchsorted(poss, pos, side="right")) - 1
            if k < 0:
                continue
            level = lst[k][1]
            broke = (c[pos - 1] <= level < c[pos]) if is_buy else \
                (c[pos - 1] >= level > c[pos])
            if not broke or np.isnan(atr[pos]):
                continue
            displacement = abs(c[pos] - level)
            # last opposite candle in the 5 bars before the break
            ob = None
            for j in range(pos, max(pos - 6, 0), -1):
                if is_buy and c[j] < o[j]:
                    ob = j; break
                if not is_buy and c[j] > o[j]:
                    ob = j; break
            if ob is None:
                continue
            key = (is_buy, ob)
            if key in used:
                continue
            used.add(key)
            zones.append({
                "is_buy": is_buy, "formed_pos": pos,
                "formed_time": idx[pos] + pd.Timedelta(minutes=15),
                "zone_hi": float(h[ob]), "zone_lo": float(l[ob]),
                "bos_level": float(level),
                "strong": bool(displacement >= min_displacement_atr * atr[pos]),
            })
    return zones


def find_signals(m15, m5, m1, spread_pts=0.0, zone_expiry_hours=72,
                 confirm_window_hours=12, max_risk_pct=0.04,
                 min_risk_pct=0.0005):
    """Zone -> wait -> M5 confirmation -> entry. Returns (df, stats)."""
    zones = find_zones(m15)
    trend_m5 = _trend_series(m15, m5.index)
    m5_swings = _swings(m5)
    h5, l5, c5 = (m5[x].to_numpy() for x in ("High", "Low", "Close"))
    stats = {"zones": len(zones), "touched": 0, "invalidated": 0,
             "left_no_confirmation": 0, "confirmed": 0, "a1": 0}
    trades, seen_touch = [], set()
    for z in zones:
        is_buy = z["is_buy"]
        near = z["zone_hi"] if is_buy else z["zone_lo"]   # edge price meets
        far = z["zone_lo"] if is_buy else z["zone_hi"]    # invalidation side
        height = max(z["zone_hi"] - z["zone_lo"], 1e-9)
        start = m5.index.searchsorted(z["formed_time"], side="left")
        deadline = z["formed_time"] + pd.Timedelta(hours=zone_expiry_hours)
        touch = None
        for pos in range(start, len(m5)):
            if m5.index[pos] > deadline:
                break
            if is_buy:
                if c5[pos] < far:
                    stats["invalidated"] += 1; break
                if l5[pos] <= near:
                    touch = pos; break
            else:
                if c5[pos] > far:
                    stats["invalidated"] += 1; break
                if h5[pos] >= near:
                    touch = pos; break
        if touch is None:
            continue
        stats["touched"] += 1
        fresh = (round(near, 4), is_buy) not in seen_touch
        seen_touch.add((round(near, 4), is_buy))
        # confirmation window: CHoCH in zone direction, else delete
        end = min(len(m5) - 1, touch + int(confirm_window_hours * 12))
        choch = _find_choch(m5, m5_swings, touch, end, is_buy)
        # price leaving without confirmation deletes the setup
        leave_pos = None
        for pos in range(touch, end + 1):
            if is_buy and c5[pos] > near + height:
                leave_pos = pos; break
            if not is_buy and c5[pos] < near - height:
                leave_pos = pos; break
            if is_buy and c5[pos] < far:
                leave_pos = pos; break
            if not is_buy and c5[pos] > far:
                leave_pos = pos; break
        if choch is None or (leave_pos is not None
                             and leave_pos < choch["pos"]):
            stats["left_no_confirmation"] += 1
            continue
        cpos = choch["pos"]
        entry_time = m5.index[cpos] + pd.Timedelta(minutes=5)
        epos = m1.index.searchsorted(entry_time, side="left")
        if epos >= len(m1):
            continue
        entry = float(m1["Open"].iloc[epos]) + (spread_pts if is_buy else 0.0)
        buffer = max(spread_pts, 0.1 * height)
        sl = far - buffer if is_buy else far + buffer
        risk = entry - sl if is_buy else sl - entry
        if risk <= 0 or not (min_risk_pct * entry <= risk
                             <= max_risk_pct * entry):
            continue
        # no chase: entry must still be near the zone (within 1R)
        if abs(entry - near) > risk:
            stats["left_no_confirmation"] += 1
            continue
        trend_align = trend_m5[cpos] == (1 if is_buy else -1)
        quick = (m5.index[cpos] - m5.index[touch]) <= pd.Timedelta(hours=2)
        score = int(fresh) + int(trend_align) + int(z["strong"]) + int(quick)
        grade = "A1" if score >= 3 else "non-A1"
        stats["confirmed"] += 1
        stats["a1"] += grade == "A1"
        trades.append({
            "Direction": "BUY" if is_buy else "SELL",
            "Grade": grade, "Score": score,
            "ZoneHi": z["zone_hi"], "ZoneLo": z["zone_lo"],
            "ZoneFormed": z["formed_time"], "TouchTime": m5.index[touch],
            "ConfirmTime": m5.index[cpos], "ConfirmLevel": choch["level"],
            "EntryTime": m1.index[epos], "Entry": entry,
            "Stop_Loss": sl, "Risk": risk,
            "Take_Profit": entry + 5 * risk if is_buy else entry - 5 * risk,
        })
    df = pd.DataFrame(trades)
    if len(df):
        df = df.sort_values("EntryTime").reset_index(drop=True)
    return df, stats


def simulate_ladder(trades, df, spread_pts=0.0, risk_amount=25.0,
                    initial_balance=1000.0, ladder=LADDER,
                    a1_only=False, non_a1_frac=0.5):
    """One trade at a time, KD management ladder on the M1 path.

    A1 risks risk_amount, non-A1 risks non_a1_frac of it (PnL_R is
    always in units of the trade's own 1R; Balance uses sized risk).
    Same-bar: stop/BE checked before each target (conservative)."""
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    idx = df.index
    balance, peak, max_dd = initial_balance, initial_balance, 0.0
    taken, open_until = [], None
    ordered = trades.sort_values("EntryTime") if len(trades) else trades
    for t in ordered.itertuples():
        if a1_only and t.Grade != "A1":
            continue
        if open_until is not None and t.EntryTime < open_until:
            continue
        pos = idx.searchsorted(pd.Timestamp(t.EntryTime), side="left")
        if pos >= len(df):
            continue
        is_buy = t.Direction == "BUY"
        risk = abs(t.Entry - t.Stop_Loss)
        targets = [(t.Entry + r * risk if is_buy else t.Entry - r * risk,
                    r, frac) for r, frac in ladder]
        remaining, pnl_r, stage = 1.0, 0.0, 0
        be_active, result, exit_pos = False, "OPEN", len(df) - 1
        for p in range(pos, len(df)):
            stop = t.Entry if be_active else t.Stop_Loss
            stopped = (low[p] <= stop) if is_buy else \
                (high[p] + spread_pts >= stop)
            if stopped and (be_active or p > pos or True):
                # entry bar: stop can hit, targets cannot (conservative)
                pnl_r += remaining * (0.0 if be_active else -1.0)
                result = "BE" if be_active else "SL"
                exit_pos = p
                remaining = 0.0
                break
            if p == pos:
                continue
            while stage < len(targets):
                price, r_mult, frac = targets[stage]
                hit = (high[p] >= price) if is_buy else \
                    (low[p] + spread_pts <= price)
                if not hit:
                    break
                take = min(frac, remaining)
                pnl_r += take * r_mult
                remaining -= take
                stage += 1
                if stage == 1:
                    be_active = True  # 1:1 secure -> breakeven
                if remaining <= 1e-9:
                    result, exit_pos = "RUNNER_5R", p
                    break
            if result != "OPEN":
                break
        if result == "OPEN":
            continue
        if result == "BE":
            result = f"BE_after_{stage}R" if stage else "BE"
        sized_risk = risk_amount if t.Grade == "A1" \
            else risk_amount * non_a1_frac
        balance += sized_risk * pnl_r
        peak = max(peak, balance)
        max_dd = max(max_dd, peak - balance)
        open_until = idx[exit_pos]
        row = t._asdict()
        row.update(Result=result, ExitTime=idx[exit_pos],
                   PnL_R=round(pnl_r, 3), SizedRisk=sized_risk,
                   Balance=round(balance, 2), StagesHit=stage)
        taken.append(row)
    taken_df = pd.DataFrame(taken)
    n = len(taken_df)
    summary = {
        "trades": n,
        "a1_trades": int((taken_df.Grade == "A1").sum()) if n else 0,
        "sl": int((taken_df.Result == "SL").sum()) if n else 0,
        "runner_5r": int((taken_df.Result == "RUNNER_5R").sum()) if n else 0,
        "net_r_own": round(float(taken_df["PnL_R"].sum()), 2) if n else 0.0,
        "final_balance": round(balance, 2),
        "max_drawdown": round(max_dd, 2),
    }
    return taken_df, summary
