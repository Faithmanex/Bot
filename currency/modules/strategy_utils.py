"""Shared, strictly causal helper utilities for trading strategies.

Centralizes common indicator, multi-timeframe alignment, stop-loss placement,
and output formatting helpers so individual strategy modules stay concise,
consistent, and easy to maintain.
"""
import os
import numpy as np
import pandas as pd

from currency.settings import HISTORY_DATA_DIR

SIGNAL_COLUMNS = [
    "Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio",
]

HTF_TIMEFRAME_MAP = {
    "M10": ("10min", pd.Timedelta(minutes=10)),
    "M15": ("15min", pd.Timedelta(minutes=15)),
    "M30": ("30min", pd.Timedelta(minutes=30)),
    "H1": ("1h", pd.Timedelta(hours=1)),
    "H2": ("2h", pd.Timedelta(hours=2)),
    "H4": ("4h", pd.Timedelta(hours=4)),
    "H8": ("8h", pd.Timedelta(hours=8)),
    "D1": ("1D", pd.Timedelta(days=1)),
}

KNOWN_SYMBOL_POINTS = {
    "Volatility 100 Index": 0.01,
    "Volatility 75 Index": 0.01,
    "Volatility 50 Index": 0.0001,
    "Volatility 25 Index": 0.001,
    "Volatility 10 Index": 0.001,
    "Volatility 100 (1s) Index": 0.01,
    "Volatility 75 (1s) Index": 0.01,
    "Volatility 50 (1s) Index": 0.01,
    "Volatility 25 (1s) Index": 0.01,
    "Volatility 10 (1s) Index": 0.01,
    "Volatility 250 (1s) Index": 1e-5,
    "Step Index": 0.1,
    "BTCUSD": 0.001,
    "XAUUSD": 0.01,
    "EURUSD": 1e-5,
    "GBPUSD": 1e-5,
    "USDJPY": 1e-3,
    "EURJPY": 1e-3,
    "GBPJPY": 1e-3,
}


def infer_point_size(symbol, sample_price=None):
    """Best-effort MT5 point size when offline so spreads aren't mis-scaled by 1000x."""
    sym = str(symbol or "").strip()
    if sym in KNOWN_SYMBOL_POINTS:
        return KNOWN_SYMBOL_POINTS[sym]
    up = sym.upper()
    if len(up) == 6 and up.isalpha():
        return 1e-3 if up.endswith("JPY") else 1e-5
    if sample_price is not None and np.isfinite(sample_price) and 0 < sample_price < 5.0:
        return 1e-5
    return 0.01


def empty_signals_df():
    return pd.DataFrame(columns=SIGNAL_COLUMNS)


def finalize_signals_df(trades):
    if not trades:
        return empty_signals_df()
    out = pd.DataFrame(trades)
    out.sort_values("Occurence", inplace=True)
    return out[SIGNAL_COLUMNS].reset_index(drop=True)


def calc_ema(arr, period):
    span = max(2, int(round(period)))
    return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def calc_atr(high, low, close, period=14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    if len(c) == 0:
        return np.empty(0, dtype=float)
    prev = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    tr[0] = h[0] - l[0]
    return pd.Series(tr).rolling(max(1, int(period))).mean().to_numpy(dtype=float)


def load_htf_with_warmup(ltf_df, symbol, htf_tf):
    """Resample LTF OHLC to HTF and prepend local HTF CSV history if available."""
    tf_key = str(htf_tf or "").upper()
    if tf_key not in HTF_TIMEFRAME_MAP or ltf_df is None or ltf_df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    rule, _ = HTF_TIMEFRAME_MAP[tf_key]
    ltf_idx = ltf_df.index
    if ltf_idx.tz is not None:
        ltf_idx = ltf_idx.tz_convert(None)

    ltf_work = ltf_df[["Open", "High", "Low", "Close"]].copy()
    ltf_work.index = ltf_idx
    resampled = ltf_work.resample(rule, label="left", closed="left").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
    }).dropna()

    htf = resampled
    if symbol:
        csv_path = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{tf_key}.csv")
        if os.path.exists(csv_path) and os.path.getsize(csv_path) > 64:
            try:
                tmp = pd.read_csv(csv_path)
                col_map = {col.lower(): col for col in tmp.columns}
                tcol = col_map.get("time", "time")
                tmp["time"] = pd.to_datetime(tmp[tcol])
                if tmp["time"].dt.tz is not None:
                    tmp["time"] = tmp["time"].dt.tz_convert(None)
                tmp.set_index("time", inplace=True)
                tmp.rename(columns={
                    col_map.get("open", "open"): "Open",
                    col_map.get("high", "high"): "High",
                    col_map.get("low", "low"): "Low",
                    col_map.get("close", "close"): "Close",
                }, inplace=True)
                tmp = tmp[["Open", "High", "Low", "Close"]].sort_index()
                if len(tmp) > 0 and not resampled.empty:
                    pre = tmp[tmp.index < resampled.index[0]]
                    if len(pre) > 0:
                        htf = pd.concat([pre, resampled]).sort_index()
                        htf = htf[~htf.index.duplicated(keep="last")]
            except Exception:
                pass
    return htf


def causal_htf_ema_bias(df, symbol, htf_tf, fast=20, slow=50):
    """Strictly causal HTF Dual-EMA bias (+1 bull, -1 bear, 0 neutral).

    An HTF candle opening at T with duration D closes at T + D, so its bias
    is only visible to LTF bars with timestamp >= T + D.
    """
    n = len(df)
    aligned = np.zeros(n, dtype=np.int8)
    tf_key = str(htf_tf or "").upper()
    if n == 0 or not tf_key or tf_key == "OFF" or tf_key not in HTF_TIMEFRAME_MAP:
        return aligned

    htf = load_htf_with_warmup(df, symbol, tf_key)
    slow_n = max(3, int(round(slow)))
    if len(htf) < slow_n + 2:
        return aligned

    hc = htf["Close"].to_numpy(dtype=float)
    ef = calc_ema(hc, fast)
    es = calc_ema(hc, slow_n)
    slope = ef - np.roll(ef, 1)
    bias = np.zeros(len(htf), dtype=np.int8)
    bias[(ef > es) & (hc > es) & (slope > 0)] = 1
    bias[(ef < es) & (hc < es) & (slope < 0)] = -1
    bias[:slow_n] = 0

    _, delta = HTF_TIMEFRAME_MAP[tf_key]
    ltf_idx = df.index.tz_convert(None) if df.index.tz is not None else df.index
    close_ns = (htf.index + delta).asi8
    pos = np.searchsorted(close_ns, ltf_idx.asi8, side="right") - 1
    valid = pos >= 0
    aligned[valid] = bias[pos[valid]]
    return aligned


def compute_sl_distance(
    is_buy,
    entry,
    atr_val,
    sl_mode="atr",
    sl_atr=1.8,
    swing_low=None,
    swing_high=None,
    band_low=None,
    band_high=None,
    sl_buffer_atr=0.15,
    min_sl_atr=0.5,
    max_sl_atr=5.0,
):
    """Compute a bounded, positive stop-loss distance for ATR, swing, or Donchian stops.

    Modes:
      - ``atr``:      ``sl_atr * atr_val``
      - ``swing``:    distance to last confirmed fractal swing low (BUY) / high (SELL) + buffer
      - ``donchian``: distance to opposite Donchian channel band + buffer

    Falls back to ``sl_atr * atr_val`` if the structural anchor is unavailable or on the
    wrong side of entry. Structural distances are clamped to ``[min_sl_atr, max_sl_atr] * atr_val``.
    """
    mode = str(sl_mode or "atr").strip().lower()
    anchor = None
    if mode == "swing":
        anchor = swing_low if is_buy else swing_high
    elif mode == "donchian":
        anchor = band_low if is_buy else band_high

    if anchor is not None and np.isfinite(anchor):
        raw_sl = (anchor - sl_buffer_atr * atr_val) if is_buy else (anchor + sl_buffer_atr * atr_val)
        raw_dist = (entry - raw_sl) if is_buy else (raw_sl - entry)
        if raw_dist > 0.0:
            lo = min_sl_atr * atr_val
            hi = max_sl_atr * atr_val
            return float(np.clip(raw_dist, lo, hi))

    return float(sl_atr * atr_val)
