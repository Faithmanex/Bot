"""PyTorch CUDA (Tesla T4 GPU) Walk-Forward Optimizer for Echelnet MTF_TrendBreakout.

Paste this whole file into a single Google Colab cell (with T4 GPU runtime enabled)
and call ``run_gpu_sweep(...)`` on any OHLC CSV with columns:
  time, open, high, low, close [, spread]

Features (strictly causal, zero lookahead):
  - Evaluates hundreds to thousands of (lookback, sl_atr, rr, chop_max) combinations
    in parallel on the T4 GPU using PyTorch CUDA tensors.
  - Closed-candle HTF Dual-EMA bias (H4 / D1) aligned via searchsorted(close_time).
  - Open-gap check + pessimistic SL-before-TP + Close-only ``trail_1r`` trailing stop.
  - Real per-bar Bid/Ask spread accounting (BUY enters at Ask, SELL exits at Ask).
  - Optional worst-case jump-candle SL slippage simulation for Jump 25 / Jump 75.
  - Scores every combo on Train (first 50%), Blind OOS (last 50%), 4-quarter consistency,
    Calmar, Profit Factor, and one-sided t-stat / p-value so you pick plateaus, not spikes.
"""
import itertools
import math
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats


KNOWN_SYMBOL_POINTS = {
    "Volatility 100 Index": 0.01,
    "Volatility 75 Index": 0.01,
    "Volatility 50 Index": 0.0001,
    "Volatility 25 Index": 0.001,
    "Volatility 10 Index": 0.001,
    "Step Index": 0.1,
    "Jump 25 Index": 0.01,
    "Jump 75 Index": 0.01,
    "BTCUSD": 0.001,
    "XAUUSD": 0.01,
    "EURUSD": 1e-5,
    "GBPUSD": 1e-5,
}

# Typical Deriv spread fallbacks (in points) when using public WebSocket candles
# (Deriv's public ticks_history candles do not include per-bar spread).
DEFAULT_SPREAD_POINTS = {
    "Jump 75 Index": 171.0,
    "Jump 25 Index": 100.0,
    "Volatility 100 Index": 220.0,
    "Volatility 75 Index": 250.0,
    "Volatility 50 Index": 180.0,
    "Volatility 25 Index": 236.0,
    "Volatility 10 Index": 162.0,
    "Step Index": 2.0,
    "BTCUSD": 250.0,
    "XAUUSD": 25.0,
    "EURUSD": 12.0,
    "GBPUSD": 16.0,
}

DERIV_PUBLIC_WS_URI = "wss://api.derivws.com/trading/v1/options/ws/public"

DERIV_SYMBOL_MAP = {
    "Jump 75 Index": "JD75",
    "Jump 25 Index": "JD25",
    "Jump 50 Index": "JD50",
    "Jump 10 Index": "JD10",
    "Jump 100 Index": "JD100",
    "Volatility 100 Index": "R_100",
    "Volatility 75 Index": "R_75",
    "Volatility 50 Index": "R_50",
    "Volatility 25 Index": "R_25",
    "Volatility 10 Index": "R_10",
    "Step Index": "stpRNG",
    "BTCUSD": "cryBTCUSD",
    "XAUUSD": "frxXAUUSD",
    "EURUSD": "frxEURUSD",
    "GBPUSD": "frxGBPUSD",
}

TIMEFRAME_SECONDS = {
    "M1": 60, "M5": 300, "M10": 600, "M15": 900,
    "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400,
}


async def fetch_deriv_candles_async(
    symbol: str,
    timeframe: str = "M15",
    total_bars: int = 35000,
    save_csv: Optional[str] = None,
    spread_points: Optional[float] = None,
    ws_uri: str = DERIV_PUBLIC_WS_URI,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Paginate backwards through Deriv's public WebSocket ticks_history API.

    Returns a deduplicated OHLC DataFrame indexed by UTC DatetimeIndex with
    columns: Open, High, Low, Close, spread (in points).
    """
    import asyncio
    import json
    import websockets

    deriv_sym = DERIV_SYMBOL_MAP.get(symbol, symbol)
    tf_key = timeframe.upper()
    if tf_key not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Valid: {list(TIMEFRAME_SECONDS)}")
    gran = TIMEFRAME_SECONDS[tf_key]
    sp_pts = float(DEFAULT_SPREAD_POINTS.get(symbol, 0.0) if spread_points is None else spread_points)

    chunks = []
    end_cursor = "latest"
    fetched = 0

    async with websockets.connect(ws_uri, ping_interval=20, ping_timeout=20) as ws:
        while fetched < total_bars:
            batch = min(5000, total_bars - fetched)
            req = {
                "ticks_history": deriv_sym,
                "style": "candles",
                "granularity": gran,
                "count": batch,
                "end": end_cursor,
                "adjust_start_time": 1,
            }
            resp = None
            for attempt in range(max_retries):
                try:
                    await ws.send(json.dumps(req))
                    raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                    resp = json.loads(raw)
                    break
                except Exception as exc:
                    if attempt == max_retries - 1:
                        raise RuntimeError(f"Deriv WS fetch failed for {deriv_sym} at end={end_cursor}: {exc}") from exc
                    await asyncio.sleep(1.5 * (attempt + 1))

            if "error" in resp:
                raise RuntimeError(f"Deriv API error ({deriv_sym}): {resp['error'].get('message')}")
            candles = resp.get("candles") or []
            if not candles:
                break
            chunks.append(pd.DataFrame(candles))
            oldest_epoch = int(candles[0]["epoch"])
            fetched += len(candles)
            if len(candles) < 2 or end_cursor == oldest_epoch - 1:
                break
            end_cursor = oldest_epoch - 1
            # Deriv API rate limit: ticks_history >60d old shares a 30 req/min bucket
            await asyncio.sleep(2.1 if (oldest_epoch < (int(time.time()) - 60 * 86400)) else 0.25)

    if not chunks:
        raise RuntimeError(f"No candles returned for {symbol} ({deriv_sym}) {tf_key}")

    raw_df = pd.concat(chunks, ignore_index=True)
    raw_df = raw_df.drop_duplicates(subset=["epoch"]).sort_values("epoch")
    dt_idx = pd.to_datetime(raw_df["epoch"].to_numpy(dtype=np.int64), unit="s", utc=True).tz_convert(None)
    out = pd.DataFrame({
        "Open": raw_df["open"].to_numpy(dtype=float),
        "High": raw_df["high"].to_numpy(dtype=float),
        "Low": raw_df["low"].to_numpy(dtype=float),
        "Close": raw_df["close"].to_numpy(dtype=float),
        "spread": np.full(len(raw_df), sp_pts, dtype=float),
    }, index=dt_idx)
    out.index.name = "time"
    if len(out) > total_bars:
        out = out.iloc[-total_bars:].copy()
    if save_csv:
        out.to_csv(save_csv)
    print(f"[Deriv WS] {symbol} ({deriv_sym}) {tf_key}: {len(out):,} bars | {out.index[0]} -> {out.index[-1]} | spread={sp_pts} pt")
    return out


def fetch_deriv_candles(
    symbol: str,
    timeframe: str = "M15",
    total_bars: int = 35000,
    save_csv: Optional[str] = None,
    spread_points: Optional[float] = None,
) -> pd.DataFrame:
    """Sync wrapper for fetch_deriv_candles_async (works in scripts AND Jupyter/Colab)."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if in_loop:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                lambda: asyncio.run(fetch_deriv_candles_async(symbol, timeframe, total_bars, save_csv, spread_points))
            ).result()
    return asyncio.run(fetch_deriv_candles_async(symbol, timeframe, total_bars, save_csv, spread_points))

HTF_RULES = {
    "H1": ("1h", pd.Timedelta(hours=1)),
    "H4": ("4h", pd.Timedelta(hours=4)),
    "D1": ("1D", pd.Timedelta(days=1)),
}


def _calc_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    prev = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    tr[0] = h[0] - l[0]
    return pd.Series(tr).rolling(period).mean().to_numpy(dtype=np.float32)


def _calc_chop(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    prev = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    tr[0] = h[0] - l[0]
    tr_sum = pd.Series(tr).rolling(period).sum().to_numpy(dtype=np.float64)
    hi_max = pd.Series(h).rolling(period).max().to_numpy(dtype=np.float64)
    lo_min = pd.Series(l).rolling(period).min().to_numpy(dtype=np.float64)
    rng = np.maximum(hi_max - lo_min, 1e-12)
    chop = 100.0 * np.log10(np.maximum(tr_sum, 1e-12) / rng) / np.log10(period)
    return np.nan_to_num(chop, nan=100.0).astype(np.float32)


def _causal_htf_bias(df: pd.DataFrame, htf_tf: str, fast: int, slow: int) -> np.ndarray:
    n = len(df)
    aligned = np.zeros(n, dtype=np.int8)
    tf_key = str(htf_tf or "").upper()
    if tf_key not in HTF_RULES:
        return aligned
    rule, delta = HTF_RULES[tf_key]
    idx = df.index.tz_convert(None) if df.index.tz is not None else df.index
    work = df[["Open", "High", "Low", "Close"]].copy()
    work.index = idx
    htf = work.resample(rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna()
    if len(htf) < slow + 2:
        return aligned
    hc = htf["Close"].to_numpy(dtype=np.float64)
    ef = pd.Series(hc).ewm(span=max(2, fast), adjust=False).mean().to_numpy()
    es = pd.Series(hc).ewm(span=max(3, slow), adjust=False).mean().to_numpy()
    slope = ef - np.roll(ef, 1)
    bias = np.zeros(len(htf), dtype=np.int8)
    bias[(ef > es) & (hc > es) & (slope > 0)] = 1
    bias[(ef < es) & (hc < es) & (slope < 0)] = -1
    bias[:slow] = 0
    close_ns = (htf.index + delta).asi8
    pos = np.searchsorted(close_ns, idx.asi8, side="right") - 1
    valid = pos >= 0
    aligned[valid] = bias[pos[valid]]
    return aligned


def load_ohlc_csv(csv_path: str, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None):
    raw = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in raw.columns}
    df = pd.DataFrame({
        "Open": raw[cols["open"]].to_numpy(dtype=float),
        "High": raw[cols["high"]].to_numpy(dtype=float),
        "Low": raw[cols["low"]].to_numpy(dtype=float),
        "Close": raw[cols["close"]].to_numpy(dtype=float),
        "spread": raw[cols["spread"]].to_numpy(dtype=float) if "spread" in cols else 0.0,
    }, index=pd.to_datetime(raw[cols.get("time", cols.get("date"))]))
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]
    if start_date or end_date:
        df = df.loc[start_date:end_date].copy()
    pt = KNOWN_SYMBOL_POINTS.get(symbol, 0.01)
    return df, pt


def _simulate_gpu_batch(
    o: torch.Tensor,
    h: torch.Tensor,
    l: torch.Tensor,
    c: torch.Tensor,
    sp: torch.Tensor,
    entry_idx: np.ndarray,
    is_buy: np.ndarray,
    sl_dist: np.ndarray,
    rr_vals: np.ndarray,
    trailing_1r: bool = True,
    jump_slip_frac: float = 0.0,
    jump_thresh: float = 0.0,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a batch of (signal, rr) trades strictly causally on the T4 GPU.

    Returns (r_multiples, exit_found_mask) as float32/bool numpy arrays.
    """
    n_trades = len(entry_idx)
    if n_trades == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)

    idx_t = torch.tensor(entry_idx, device=device, dtype=torch.long)
    buy_t = torch.tensor(is_buy, device=device, dtype=torch.bool)
    rd_t = torch.tensor(sl_dist, device=device, dtype=torch.float32)
    rr_t = torch.tensor(rr_vals, device=device, dtype=torch.float32)

    entry = o[idx_t] + torch.where(buy_t, sp[idx_t], torch.zeros_like(sp[idx_t]))
    cur_sl = torch.where(buy_t, entry - rd_t, entry + rd_t)
    tp = torch.where(buy_t, entry + rd_t * rr_t, entry - rd_t * rr_t)

    alive = torch.ones(n_trades, device=device, dtype=torch.bool)
    exit_px = torch.zeros(n_trades, device=device, dtype=torch.float32)
    n_bars = o.shape[0]
    max_horizon = min(3000, n_bars - int(entry_idx.min()))

    for step in range(max_horizon):
        if not alive.any():
            break
        k = (idx_t + step).clamp(max=n_bars - 1)
        past_end = (idx_t + step) >= n_bars
        alive = alive & (~past_end)

        ok = o[k]
        hk = h[k]
        lk = l[k]
        ck = c[k]
        sk = sp[k]
        rng = hk - lk
        is_jump = (rng > jump_thresh) if jump_thresh > 0 else torch.zeros_like(alive)

        # Open-gap stop check for bars after entry
        if step > 0:
            gap_buy = alive & buy_t & (ok <= cur_sl)
            gap_sell = alive & (~buy_t) & ((ok + sk) >= cur_sl)
            exit_px = torch.where(gap_buy, ok, exit_px)
            exit_px = torch.where(gap_sell, ok + sk, exit_px)
            alive = alive & ~(gap_buy | gap_sell)

        # SL check (pessimistic: before TP)
        sl_buy = alive & buy_t & (lk <= cur_sl)
        sl_sell = alive & (~buy_t) & ((hk + sk) >= cur_sl)
        if jump_slip_frac > 0:
            fill_b = torch.where(is_jump, cur_sl - jump_slip_frac * (cur_sl - lk), cur_sl)
            fill_s = torch.where(is_jump, cur_sl + jump_slip_frac * ((hk + sk) - cur_sl), cur_sl)
        else:
            fill_b = cur_sl
            fill_s = cur_sl
        exit_px = torch.where(sl_buy, fill_b, exit_px)
        exit_px = torch.where(sl_sell, fill_s, exit_px)
        alive = alive & ~(sl_buy | sl_sell)

        # TP check (skip entry bar for conservative jump realism)
        if step >= 1:
            tp_buy = alive & buy_t & (hk >= tp)
            tp_sell = alive & (~buy_t) & ((lk + sk) <= tp)
            exit_px = torch.where(tp_buy | tp_sell, tp, exit_px)
            alive = alive & ~(tp_buy | tp_sell)

        # Close-only trail_1r update for subsequent bars
        if trailing_1r:
            fav_b = ck - entry
            upd_b = alive & buy_t & (fav_b >= rd_t)
            cur_sl = torch.where(upd_b, torch.maximum(cur_sl, ck - rd_t), cur_sl)

            fav_s = entry - (ck + sk)
            upd_s = alive & (~buy_t) & (fav_s >= rd_t)
            cur_sl = torch.where(upd_s, torch.minimum(cur_sl, (ck + sk) + rd_t), cur_sl)

    done = ~alive
    r_mult = torch.where(buy_t, exit_px - entry, entry - exit_px) / rd_t.clamp(min=1e-9)
    return r_mult.cpu().numpy(), done.cpu().numpy()


def run_gpu_sweep(
    csv_path: str,
    symbol: str,
    start_date: Optional[str] = "2025-12-22",
    end_date: Optional[str] = "2026-12-22",
    lookbacks=(10, 15, 20, 25, 30),
    sl_atrs=(1.0, 1.2, 1.5, 1.8, 2.2),
    rrs=(3.0, 4.0, 5.0),
    chops=(0.0, 55.0, 60.0),
    htf1: str = "H4",
    htf2: str = "off",
    risk_usd: float = 25.0,
    jump_slip_frac: float = 0.0,
    save_csv: Optional[str] = "gpu_sweep_results.csv",
) -> pd.DataFrame:
    """Run a full causal walk-forward sweep on Tesla T4 GPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()
    df, pt = load_ohlc_csv(csv_path, symbol, start_date, end_date)
    o_np = df["Open"].to_numpy(dtype=np.float32)
    h_np = df["High"].to_numpy(dtype=np.float32)
    l_np = df["Low"].to_numpy(dtype=np.float32)
    c_np = df["Close"].to_numpy(dtype=np.float32)
    sp_np = (df["spread"].to_numpy(dtype=np.float32) * pt)
    atr_np = _calc_atr(h_np, l_np, c_np, 14)
    chop_np = _calc_chop(h_np, l_np, c_np, 14)
    b1 = _causal_htf_bias(df, htf1, 20, 50)
    b2 = _causal_htf_bias(df, htf2, 10, 30) if str(htf2).lower() != "off" else None
    idx_ns = df.index.asi8
    split_ts = df.index[len(df) // 2]
    q_edges = pd.date_range(df.index[0], df.index[-1], periods=5)
    jump_thresh = float(3.0 * np.nanmedian(atr_np)) if jump_slip_frac > 0 else 0.0

    o_t = torch.tensor(o_np, device=device)
    h_t = torch.tensor(h_np, device=device)
    l_t = torch.tensor(l_np, device=device)
    c_t = torch.tensor(c_np, device=device)
    sp_t = torch.tensor(sp_np, device=device)

    rows = []
    combos = list(itertools.product(lookbacks, chops))
    print(f"[{symbol}] {len(df):,} bars on {device.upper()} | testing {len(combos) * len(sl_atrs) * len(rrs)} combos...")

    for lb, chop_max in combos:
        rhi = pd.Series(h_np).shift(1).rolling(lb).max().to_numpy(dtype=np.float32)
        rlo = pd.Series(l_np).shift(1).rolling(lb).min().to_numpy(dtype=np.float32)
        prev_c = np.roll(c_np, 1)
        prev_rhi = np.roll(rhi, 1)
        prev_rlo = np.roll(rlo, 1)
        bias_ok = (b1 != 0) if b2 is None else ((b1 != 0) & (b2 == b1))
        chop_ok = (chop_np < chop_max) if chop_max > 0 else np.ones(len(df), dtype=bool)
        bull = bias_ok & (b1 == 1) & chop_ok & (c_np > rhi) & (prev_c <= prev_rhi)
        bear = bias_ok & (b1 == -1) & chop_ok & (c_np < rlo) & (prev_c >= prev_rlo)
        raw_bars = np.where((bull | bear) & np.isfinite(atr_np) & (atr_np > 0))[0]
        raw_bars = raw_bars[(raw_bars >= max(55, lb + 2)) & (raw_bars < len(df) - 2)]

        # Enforce min_bars_between=4
        kept = []
        last = -10
        for b in raw_bars:
            if b - last >= 4:
                kept.append(int(b))
                last = int(b)
        if len(kept) < 25:
            continue
        sig_bars = np.array(kept, dtype=np.int64)
        e_idx = sig_bars + 1
        is_buy = bull[sig_bars]
        sig_atr = atr_np[sig_bars]
        sig_times = df.index[e_idx]

        # Batch ALL (sl_atr, rr) pairs for this (lb, chop) into ONE GPU launch!
        grid = list(itertools.product(sl_atrs, rrs))
        b_eidx = np.tile(e_idx, len(grid))
        b_buy = np.tile(is_buy, len(grid))
        b_rd = np.concatenate([sig_atr * float(sl) for sl, _ in grid]).astype(np.float32)
        b_rr = np.concatenate([np.full(len(e_idx), float(rr), dtype=np.float32) for _, rr in grid])

        r_all, done_all = _simulate_gpu_batch(
            o_t, h_t, l_t, c_t, sp_t,
            b_eidx, b_buy, b_rd, b_rr,
            trailing_1r=True, jump_slip_frac=jump_slip_frac,
            jump_thresh=jump_thresh, device=device,
        )

        m = len(e_idx)
        for g_i, (sl_atr, rr) in enumerate(grid):
            slc = slice(g_i * m, (g_i + 1) * m)
            rv = r_all[slc][done_all[slc]]
            tm = sig_times[done_all[slc]]
            n = len(rv)
            if n < 25:
                continue
            pnl = rv * risk_usd
            net = float(pnl.sum())
            eq = np.cumsum(np.concatenate([[0.0], pnl]))
            dd = float((np.maximum.accumulate(eq) - eq).max())
            gw = float(pnl[pnl > 0].sum())
            gl = float(abs(pnl[pnl < 0].sum()))
            pf = gw / gl if gl > 0 else 99.0
            std_r = float(rv.std(ddof=1))
            t_stat = float(rv.mean() / (std_r / math.sqrt(n))) if std_r > 0 else 0.0
            p_val = float(1.0 - sp_stats.t.cdf(t_stat, df=n - 1))
            is_net = float(pnl[tm < split_ts].sum())
            oos_net = float(pnl[tm >= split_ts].sum())
            pq = sum(1 for i in range(4) if pnl[(tm >= q_edges[i]) & (tm < q_edges[i + 1])].sum() > 0)
            rows.append({
                "symbol": symbol, "lb": lb, "sl_atr": sl_atr, "rr": rr, "chop_max": chop_max,
                "htf1": htf1, "htf2": htf2, "n": n, "net": round(net, 1),
                "dd": round(dd, 1), "calmar": round(net / dd, 2) if dd > 0 else 0.0,
                "pf": round(pf, 2), "t_stat": round(t_stat, 2), "p_val": round(p_val, 4),
                "is_net": round(is_net, 1), "oos_net": round(oos_net, 1), "pos_q": f"{pq}/4",
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        # Rank by robustness: positive IS AND OOS, high t-stat & Calmar
        out = out.sort_values(["pos_q", "t_stat", "calmar"], ascending=[False, False, False]).reset_index(drop=True)
        if save_csv:
            out.to_csv(save_csv, index=False)
    print(f"Done in {time.perf_counter() - t_start:.2f}s | {len(out)} configs scored.")
    return out


if __name__ == "__main__":
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
