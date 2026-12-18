"""BOS + CHoCH trend-continuation (Boss concept, 2026-12-18).

Boss chart (V100 1s, M5): market in a DOWNTREND, a BOS down prints,
price pulls back (higher low), then breaks that higher low = CHoCH
down, and you ENTER SELL from there -- continuation WITH the trend,
not a reversal buy at a discount zone. Mirror for uptrend buys.

Operationalisation (all causal, bars used only once closed):
  * Trend: M15 confirmed fractal(2) swings -- down = LH + LL,
    up = HH + HL. No trend, no trade.
  * BOS: M5 close through a confirmed swing low (downtrend) /
    swing high (uptrend).
  * Pullback: after the BOS, a confirmed higher low (sell) /
    lower high (buy) forms.
  * CHoCH: M5 close back through that pullback HL / LH.
    Enter at the next M1 bar open after the M5 close.
  * SL beyond the pullback swing extreme (+ buffer), as on Boss's
    chart (sell ~2220.74, SL ~2272.41 above the swing high).
  * TP 2R or 3R, not by force: at +1R close 50% and move the
    remainder to breakeven (see simulate_partial).

Backtest/demo only.
"""
import numpy as np
import pandas as pd

from currency.modules.limit_confirmation import _swings


def _trend_series(m15, m5_index):
    """M15 trend known at each M5 bar close: -1 down, +1 up, 0 none.
    A swing confirmed at M15 bar i is known at that bar's close
    (index + 15min)."""
    swings = _swings(m15)
    highs = [(m15.index[p] + pd.Timedelta(minutes=15), v)
             for p, v, k in swings if k == "H"]
    lows = [(m15.index[p] + pd.Timedelta(minutes=15), v)
            for p, v, k in swings if k == "L"]
    ht = np.array([t.timestamp() for t, _ in highs])
    lt = np.array([t.timestamp() for t, _ in lows])
    hv = [v for _, v in highs]
    lv = [v for _, v in lows]
    out = np.zeros(len(m5_index), dtype=int)
    close_times = np.array(
        [(t + pd.Timedelta(minutes=5)).timestamp() for t in m5_index])
    for i, ct in enumerate(close_times):
        hi = np.searchsorted(ht, ct, side="right") - 1
        li = np.searchsorted(lt, ct, side="right") - 1
        if hi >= 1 and li >= 1:
            if hv[hi] < hv[hi - 1] and lv[li] < lv[li - 1]:
                out[i] = -1
            elif hv[hi] > hv[hi - 1] and lv[li] > lv[li - 1]:
                out[i] = 1
    return out


def find_signals(m15, m5, m1, rr=2.0, spread_pts=0.0,
                 bos_window_bars=96, cooldown_bars=12,
                 max_risk_pct=0.04, min_risk_pct=0.0005):
    """Return signal trades DataFrame (Entry at next M1 open)."""
    trend = _trend_series(m15, m5.index)
    swings = _swings(m5)
    high, low, close = (m5["High"].to_numpy(), m5["Low"].to_numpy(),
                        m5["Close"].to_numpy())
    idx = m5.index
    # confirmed swings known by each bar: pointer lists
    sh = [(p, v) for p, v, k in swings if k == "H"]
    sl_ = [(p, v) for p, v, k in swings if k == "L"]
    sh_pos = np.array([p for p, _ in sh]); sh_val = [v for _, v in sh]
    sl_pos = np.array([p for p, _ in sl_]); sl_val = [v for _, v in sl_]

    trades, used_levels, last_signal = [], set(), -10 ** 9
    # BOS events: (pos, direction, level)
    bos_events = []
    for pos in range(5, len(m5) - 1):
        if trend[pos] == 0 or pos - last_signal < cooldown_bars:
            continue
        direction = trend[pos]  # -1 sell continuation, +1 buy
        # --- record BOS in trend direction at this close
        if direction == -1:
            k = np.searchsorted(sl_pos, pos, side="right") - 1
            if k >= 0:
                level = sl_val[k]
                if close[pos - 1] >= level > close[pos]:
                    bos_events.append((pos, -1, level))
        else:
            k = np.searchsorted(sh_pos, pos, side="right") - 1
            if k >= 0:
                level = sh_val[k]
                if close[pos - 1] <= level < close[pos]:
                    bos_events.append((pos, 1, level))
        # --- CHoCH through pullback HL/LH after a recent BOS
        recent = [b for b in bos_events
                  if b[1] == direction and 0 < pos - b[0] <= bos_window_bars]
        if not recent:
            continue
        bos_pos, _, bos_level = recent[-1]
        if direction == -1:
            # pullback higher low: confirmed swing low after BOS,
            # above the lowest low since BOS, broken by this close
            extreme = low[bos_pos:pos + 1].min()
            cands = [(p, v) for p, v in sl_
                     if bos_pos < p <= pos and v > extreme]
            if not cands:
                continue
            hl_pos, hl = cands[-1]
            if not (close[pos - 1] >= hl > close[pos]):
                continue
            if ("S", round(hl, 4)) in used_levels:
                continue
            pull_high = high[bos_pos:pos + 1].max()
            entry_time = idx[pos] + pd.Timedelta(minutes=5)
            epos = m1.index.searchsorted(entry_time, side="left")
            if epos >= len(m1):
                continue
            entry = float(m1["Open"].iloc[epos])
            buffer = max(spread_pts, 0.05 * abs(pull_high - entry))
            stop = pull_high + buffer
            risk = stop - entry
            if risk <= 0 or not (min_risk_pct * entry <= risk
                                 <= max_risk_pct * entry):
                continue
            if hl - entry > 0.5 * risk:  # chased too far below HL
                continue
            tp = entry - rr * risk
            used_levels.add(("S", round(hl, 4)))
            last_signal = pos
            trades.append({
                "Direction": "SELL", "BosTime": idx[bos_pos],
                "BosLevel": bos_level, "ChochTime": idx[pos],
                "ChochLevel": hl, "PullbackExtreme": pull_high,
                "EntryTime": m1.index[epos], "Entry": entry,
                "Stop_Loss": stop, "Take_Profit": tp,
                "Risk_to_Reward_Ratio": rr})
        else:
            extreme = high[bos_pos:pos + 1].max()
            cands = [(p, v) for p, v in sh
                     if bos_pos < p <= pos and v < extreme]
            if not cands:
                continue
            lh_pos, lh = cands[-1]
            if not (close[pos - 1] <= lh < close[pos]):
                continue
            if ("B", round(lh, 4)) in used_levels:
                continue
            pull_low = low[bos_pos:pos + 1].min()
            entry_time = idx[pos] + pd.Timedelta(minutes=5)
            epos = m1.index.searchsorted(entry_time, side="left")
            if epos >= len(m1):
                continue
            entry = float(m1["Open"].iloc[epos]) + spread_pts
            buffer = max(spread_pts, 0.05 * abs(entry - pull_low))
            stop = pull_low - buffer
            risk = entry - stop
            if risk <= 0 or not (min_risk_pct * entry <= risk
                                 <= max_risk_pct * entry):
                continue
            if entry - lh > 0.5 * risk:
                continue
            tp = entry + rr * risk
            used_levels.add(("B", round(lh, 4)))
            last_signal = pos
            trades.append({
                "Direction": "BUY", "BosTime": idx[bos_pos],
                "BosLevel": bos_level, "ChochTime": idx[pos],
                "ChochLevel": lh, "PullbackExtreme": pull_low,
                "EntryTime": m1.index[epos], "Entry": entry,
                "Stop_Loss": stop, "Take_Profit": tp,
                "Risk_to_Reward_Ratio": rr})
    return pd.DataFrame(trades)


def simulate_partial(trades, df, rr=2.0, spread_pts=0.0,
                     risk_amount=25.0, initial_balance=1000.0,
                     partial_at_r=1.0, partial_frac=0.5):
    """One trade at a time on M1 path. At +partial_at_r close
    partial_frac, remainder to breakeven. Conservative same-bar
    ordering: SL before 1R; after partial, BE before TP.
    Sell exits pay spread (adverse)."""
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    idx = df.index
    balance, peak, max_dd = initial_balance, initial_balance, 0.0
    taken, open_until = [], None
    ordered = trades.sort_values("EntryTime") if len(trades) else trades
    for t in ordered.itertuples():
        if open_until is not None and t.EntryTime < open_until:
            continue
        pos = idx.searchsorted(pd.Timestamp(t.EntryTime), side="left")
        if pos >= len(df):
            continue
        is_buy = t.Direction == "BUY"
        risk = abs(t.Entry - t.Stop_Loss)
        one_r = t.Entry + partial_at_r * risk if is_buy \
            else t.Entry - partial_at_r * risk
        tp = t.Entry + rr * risk if is_buy else t.Entry - rr * risk
        result, exit_pos, pnl_r, partial_done = "OPEN", len(df) - 1, 0.0, False
        for p in range(pos, len(df)):
            if not partial_done:
                if is_buy:
                    if low[p] <= t.Stop_Loss:
                        result, exit_pos, pnl_r = "SL", p, -1.0; break
                    if p > pos and high[p] >= one_r:
                        partial_done = True
                        pnl_r = partial_frac * partial_at_r
                        continue
                else:
                    if high[p] + spread_pts >= t.Stop_Loss:
                        result, exit_pos, pnl_r = "SL", p, -1.0; break
                    if p > pos and low[p] + spread_pts <= one_r:
                        partial_done = True
                        pnl_r = partial_frac * partial_at_r
                        continue
            else:
                rem = 1.0 - partial_frac
                if is_buy:
                    if low[p] <= t.Entry:
                        result, exit_pos = "BE", p; break
                    if high[p] >= tp:
                        result, exit_pos = "TP", p
                        pnl_r += rem * rr; break
                else:
                    if high[p] + spread_pts >= t.Entry:
                        result, exit_pos = "BE", p; break
                    if low[p] + spread_pts <= tp:
                        result, exit_pos = "TP", p
                        pnl_r += rem * rr; break
        if result == "OPEN":
            continue
        balance += risk_amount * pnl_r
        peak = max(peak, balance)
        max_dd = max(max_dd, peak - balance)
        open_until = idx[exit_pos]
        row = t._asdict()
        row.update(Result=result, ExitTime=idx[exit_pos],
                   PnL_R=round(pnl_r, 3), Balance=balance,
                   Take_Profit=tp, PartialTaken=partial_done)
        taken.append(row)
    taken_df = pd.DataFrame(taken)
    n = len(taken_df)
    summary = {
        "trades": n,
        "tp": int((taken_df.Result == "TP").sum()) if n else 0,
        "be_after_partial": int((taken_df.Result == "BE").sum()) if n else 0,
        "sl": int((taken_df.Result == "SL").sum()) if n else 0,
        "win_pct_tp": round(100 * (taken_df.Result == "TP").mean(), 1) if n else 0.0,
        "net_r": round(float(taken_df["PnL_R"].sum()), 2) if n else 0.0,
        "final_balance": round(balance, 2),
        "max_drawdown": round(max_dd, 2),
    }
    return taken_df, summary
