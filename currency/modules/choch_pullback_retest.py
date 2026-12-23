"""CHoCH pullback-retest (Boss pattern, approved replication v3,
2026-12-19).

SELL version, exactly as approved:
  1. Uptrend: HH / HL with BOS up into an EQH shelf at a
     Strong High (supply). Price is rejected there.
  2. Price crosses the last HL low -- CHoCH down. That crossed
     low is the level that matters.
  3. Price pulls back up CLOSE TO that crossed low (retest of
     the broken HL). Entry is AFTER that pullback, as price
     turns down again -- not at the marked point at the top and
     not on the first break candle. If the pullback does not
     come close to the crossed low, there is NO entry.
  4. Stop loss above the Strong High. Take profit at the
     Weak Low (prior major/origin low liquidity). BOS down
     through the post-CHoCH low confirms continuation.

MIRROR BUY: downtrend LL / LH, EQL shelf at a Strong Low,
CHoCH up crossing the last LH high, pullback down close to
that crossed high, entry after the pullback turns up, SL
below the Strong Low, TP at the Weak High.

Operationalisation (all causal; a bar is only used once closed,
swing pivots are fractal(wing) and usable only wing bars after
they form, entry is the NEXT bar open after the trigger close):
  * swing wing = 2 (same as limit_confirmation / bos_choch_trend).
  * Strong High = latest confirmed swing high, a HH over the
    previous swing high, with an EQH shelf: another confirmed
    swing high within `eqh_tol_atr` x ATR(14) below it before it
    formed (equal-highs liquidity that BOS up broke through).
  * Crossed low = latest confirmed swing low (a HL over the
    previous swing low) formed before the Strong High.
    CHoCH = first close below it after the Strong High, with no
    close above the Strong High in between (rejection).
  * Post-CHoCH leg must travel at least `min_leg_atr` x ATR
    below the crossed low before a pullback counts (so the
    break candle itself is never the entry).
  * "Close to the crossed low": pullback high reaches within
    `close_tol_frac` x (Strong High - crossed low) of the
    crossed low (default 0.15). A close back above
    crossed low + that tolerance reclaims the level and
    invalidates the setup. Setup expires `expiry_bars` after
    the CHoCH.
  * Pullback turn trigger: bearish close below the previous
    bar's low after the close-to-level condition is met.
  * SL = Strong High + `sl_buffer_atr` x ATR (default 0.10).
  * Weak Low = lowest low of the up-move in the
    `weak_lookback_bars` before the Strong High (origin liquidity).
    No minimum-RR filter in the faithful version; RR is
    reported per trade and a filtered variant can be run by
    passing min_rr.
  * One setup per Strong High/Low.

Simulation: one open position at a time per symbol, fixed $
risk, actual RR to the Weak Low/High. Conservative same-bar
ordering: if SL and TP are both touched in one bar, SL counts
first. Zero spread/slippage unless spread_pts is passed
(history_data spread column is 0.0). Backtest/demo only.
"""
import numpy as np
import pandas as pd

from currency.modules.limit_confirmation import _swings

DEFAULTS = dict(
    wing=2,
    eqh_tol_atr=1.0,
    eqh_lookback_swings=3,
    close_tol_frac=0.15,
    min_leg_atr=0.5,
    expiry_bars=48,
    sl_buffer_atr=0.10,
    sl_anchor="strong",  # "strong" = beyond Strong High/Low; "prev" = beyond swing just before it
    weak_lookback_bars=300,
    min_rr=0.0,
)


def _atr(df, period=14):
    h, l, c = (df[x].to_numpy(dtype=float)
               for x in ("High", "Low", "Close"))
    prev = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev),
                                      np.abs(l - prev)))
    tr[0] = h[0] - l[0]
    return pd.Series(tr, index=df.index).rolling(period).mean().to_numpy()


def _find_sells(df, p):
    """Sell setups on df as given. Buys run on the inverted frame."""
    o, h, l, c = (df[x].to_numpy(dtype=float)
                  for x in ("Open", "High", "Low", "Close"))
    idx = df.index
    atr = _atr(df)
    swings = _swings(df, wing=p["wing"])  # (confirm_pos, price, kind)
    sh = [(pos, v) for pos, v, k in swings if k == "H"]
    sl = [(pos, v) for pos, v, k in swings if k == "L"]
    sh_pos = np.array([x[0] for x in sh]) if sh else np.array([])
    sl_pos = np.array([x[0] for x in sl]) if sl else np.array([])

    trades, used_strong = [], set()
    setup = None  # active post-CHoCH setup awaiting pullback entry

    for i in range(20, len(df) - 1):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        # ---------- manage active setup (pullback -> entry) ----------
        if setup is not None:
            s = setup
            if i - s["choch_pos"] > p["expiry_bars"]:
                setup = None
            elif c[i] > s["crossed"] + s["tol"]:
                setup = None  # level reclaimed, CHoCH failed
            else:
                s["post_low"] = min(s["post_low"], l[i])
                if s["post_low"] <= s["crossed"] - p["min_leg_atr"] * atr[i]:
                    s["leg_done"] = True
                if s["leg_done"]:
                    if h[i] > s["pull_high"]:
                        s["pull_high"], s["pull_pos"] = h[i], i
                    if s["pull_high"] >= s["crossed"] - s["tol"]:
                        s["close_enough"] = True
                    # entry after pullback: bearish turn close
                    if (s["close_enough"] and i > s["pull_pos"]
                            and c[i] < o[i] and c[i] < l[i - 1]):
                        entry = float(o[i + 1])
                        sl_ref = s["prev_high"] if p.get("sl_anchor") == "prev" else s["strong"]
                        stop = sl_ref + p["sl_buffer_atr"] * atr[i]
                        tp = s["weak"]
                        risk = stop - entry
                        if risk > 0 and tp < entry:
                            rr = (entry - tp) / risk
                            if rr >= p["min_rr"]:
                                trades.append({
                                    "Direction": "SELL",
                                    "StrongExtreme": s["strong"],
                                    "StrongPos": s["strong_pos"],
                                    "EqhLevel": s["eqh"],
                                    "EqhPos": s["eqh_pos"],
                                    "CrossedLevel": s["crossed"],
                                    "CrossedPos": s["crossed_pos"],
                                    "ChochTime": idx[s["choch_pos"]],
                                    "ChochPos": s["choch_pos"],
                                    "PostChochLow": s["post_low"],
                                    "PullbackExtreme": s["pull_high"],
                                    "PullbackPos": s["pull_pos"],
                                    "TriggerPos": i,
                                    "EntryTime": idx[i + 1],
                                    "EntryPos": i + 1,
                                    "Entry": entry,
                                    "Stop_Loss": float(stop),
                                    "Take_Profit": float(tp),
                                    "WeakExtreme": s["weak"],
                                    "Risk_to_Reward_Ratio": float(rr),
                                })
                        setup = None
                        continue
            if setup is not None:
                continue
        # ---------- look for a fresh CHoCH down ----------
        kh = int(np.searchsorted(sh_pos, i, side="right")) - 1
        kl = int(np.searchsorted(sl_pos, i, side="right")) - 1
        if kh < 1 or kl < 1:
            continue
        strong_pos, strong = sh[kh]          # confirm pos, price
        prev_high = sh[kh - 1][1]
        crossed_pos, crossed = sl[kl]        # last HL
        prev_low = sl[kl - 1][1]
        if strong_pos in used_strong:
            continue
        # uptrend HH/HL, crossed HL formed before the Strong High
        if not (strong > prev_high and crossed > prev_low):
            continue
        if crossed_pos > strong_pos:
            continue
        # CHoCH: this close crosses the HL, previous close had not
        if not (c[i - 1] >= crossed > c[i]):
            continue
        # EQH shelf: recent swing high in the current leg near the Strong High
        eqh_start = max(0, kh - int(p["eqh_lookback_swings"]))
        eqh_cands = [(pos, v) for pos, v in sh[eqh_start:kh]
                     if strong - p["eqh_tol_atr"] * atr[i] <= v < strong]
        if not eqh_cands:
            continue
        eqh_confirm_pos, eqh_val = max(eqh_cands, key=lambda x: x[1])
        strong_bar = strong_pos - p["wing"]
        if c[strong_bar:i + 1].max() > strong:
            continue
        # Weak Low: origin liquidity -- lowest low of the up-move
        # in the lookback window before the Strong High bar
        lo = max(0, i - p["weak_lookback_bars"])
        weak = float(l[lo:strong_bar + 1].min())
        if not weak < crossed:
            continue
        used_strong.add(strong_pos)
        setup = {
            "strong": float(strong), "strong_pos": strong_bar,
            "prev_high": float(prev_high),
            "eqh": float(eqh_val),
            "eqh_pos": int(eqh_confirm_pos - p["wing"]),
            "crossed": float(crossed),
            "crossed_pos": crossed_pos - p["wing"],
            "choch_pos": i, "weak": float(weak),
            "tol": p["close_tol_frac"] * (strong - crossed),
            "post_low": float(l[i]), "leg_done": False,
            "pull_high": -np.inf, "pull_pos": i,
            "close_enough": False,
        }
    return trades


def find_signals(df, **params):
    """Sell + mirror-buy signals. df: OHLC DataFrame, DatetimeIndex."""
    p = {**DEFAULTS, **params}
    sells = _find_sells(df, p)
    inv = pd.DataFrame({
        "Open": -df["Open"], "High": -df["Low"],
        "Low": -df["High"], "Close": -df["Close"]}, index=df.index)
    buys = []
    for t in _find_sells(inv, p):
        t = dict(t)
        t["Direction"] = "BUY"
        for k in ("StrongExtreme", "EqhLevel", "CrossedLevel",
                  "PostChochLow", "PullbackExtreme", "Entry",
                  "Stop_Loss", "Take_Profit", "WeakExtreme"):
            t[k] = -t[k]
        t["PostChochHigh"] = t.pop("PostChochLow")
        buys.append(t)
    cols = ["Direction", "StrongExtreme", "CrossedLevel", "ChochTime",
            "PullbackExtreme", "EntryTime", "Entry", "Stop_Loss",
            "Take_Profit", "WeakExtreme", "Risk_to_Reward_Ratio"]
    out = pd.DataFrame(sells + buys, columns=cols if not (sells or buys)
                       else None)
    if len(out):
        out = out.sort_values("EntryTime").reset_index(drop=True)
    return out


def simulate(trades, df, risk_amount=25.0, initial_balance=1000.0,
             spread_pts=0.0, max_hold_bars=None):
    """One position at a time. SL before TP on the same bar.
    Exit at data end / max_hold close is marked EXIT_CLOSE with
    its actual R. Sell exits pay spread_pts adversely."""
    h, l, c = (df[x].to_numpy(dtype=float)
               for x in ("High", "Low", "Close"))
    idx = df.index
    balance, peak, max_dd = initial_balance, initial_balance, 0.0
    taken, open_until_pos = [], -1
    if len(trades):
        trades = trades.sort_values("EntryTime")
    for t in trades.itertuples():
        pos = int(idx.searchsorted(pd.Timestamp(t.EntryTime),
                                   side="left"))
        if pos >= len(df) or pos <= open_until_pos:
            continue
        is_buy = t.Direction == "BUY"
        risk = abs(t.Entry - t.Stop_Loss)
        if risk <= 0:
            continue
        rr = abs(t.Take_Profit - t.Entry) / risk
        result, exit_pos, pnl_r = "EXIT_CLOSE", len(df) - 1, None
        end = len(df) if max_hold_bars is None \
            else min(len(df), pos + max_hold_bars)
        for q in range(pos, end):
            if is_buy:
                if l[q] <= t.Stop_Loss:
                    result, exit_pos, pnl_r = "SL", q, -1.0
                    break
                if h[q] >= t.Take_Profit:
                    result, exit_pos, pnl_r = "TP", q, rr
                    break
            else:
                if h[q] + spread_pts >= t.Stop_Loss:
                    result, exit_pos, pnl_r = "SL", q, -1.0
                    break
                if l[q] + spread_pts <= t.Take_Profit:
                    result, exit_pos, pnl_r = "TP", q, rr
                    break
        else:
            exit_pos = end - 1
        if pnl_r is None:
            exit_px = c[exit_pos] + (0.0 if is_buy else spread_pts)
            pnl_r = ((exit_px - t.Entry) / risk if is_buy
                     else (t.Entry - exit_px) / risk)
        balance += risk_amount * pnl_r
        peak = max(peak, balance)
        max_dd = max(max_dd, peak - balance)
        open_until_pos = exit_pos
        row = t._asdict()
        row.update(Result=result, ExitTime=idx[exit_pos],
                   ExitPos=exit_pos, HoldBars=exit_pos - pos,
                   PnL_R=float(pnl_r), PnL_USD=risk_amount * pnl_r,
                   Balance=balance)
        taken.append(row)
    taken_df = pd.DataFrame(taken)
    n = len(taken_df)
    wins = taken_df[taken_df.PnL_R > 0] if n else taken_df
    losses = taken_df[taken_df.PnL_R < 0] if n else taken_df
    gross_w = float(wins.PnL_R.sum()) if n else 0.0
    gross_l = float(-losses.PnL_R.sum()) if n else 0.0
    summary = {
        "trades": n,
        "tp": int((taken_df.Result == "TP").sum()) if n else 0,
        "sl": int((taken_df.Result == "SL").sum()) if n else 0,
        "exit_close": int((taken_df.Result == "EXIT_CLOSE").sum())
        if n else 0,
        "win_pct": round(100 * float((taken_df.PnL_R > 0).mean()), 1)
        if n else 0.0,
        "net_r": round(float(taken_df.PnL_R.sum()), 2) if n else 0.0,
        "net_usd": round(risk_amount * float(taken_df.PnL_R.sum()), 2)
        if n else 0.0,
        "profit_factor": round(gross_w / gross_l, 3)
        if gross_l > 0 else None,
        "avg_rr": round(float(taken_df.Risk_to_Reward_Ratio.mean()), 2)
        if n else 0.0,
        "final_balance": round(balance, 2),
        "max_drawdown_usd": round(max_dd, 2),
    }
    return taken_df, summary
