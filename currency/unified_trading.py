try:
    import MetaTrader5 as mt5
except (ImportError, ModuleNotFoundError, Exception):
    class MockMT5:
        TIMEFRAME_M1 = 1
        TIMEFRAME_M5 = 5
        TIMEFRAME_M10 = 10
        TIMEFRAME_M15 = 15
        TIMEFRAME_M30 = 30
        TIMEFRAME_H1 = 16385
        TIMEFRAME_H4 = 16388
        TIMEFRAME_D1 = 16408
        TRADE_ACTION_REMOVE = 8
        TRADE_RETCODE_DONE = 10009
        
        @staticmethod
        def initialize(*args, **kwargs):
            return False
        
        @staticmethod
        def shutdown():
            pass

        @staticmethod
        def symbol_info(symbol):
            return None

        @staticmethod
        def last_error():
            return "MT5 C-extension library not available on this Python runtime"
            
        @staticmethod
        def copy_rates_range(symbol, timeframe, start, end):
            return None

        @staticmethod
        def orders_get(symbol=None):
            return []

    mt5 = MockMT5()
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
try:
    import matplotlib
    import matplotlib.pyplot as plt
    import mplfinance as mpf
except Exception:
    mpf = None
    plt = None
import numpy as np
try:
    from scipy.signal import savgol_filter, argrelextrema
except Exception:
    def savgol_filter(x, window_length, polyorder):
        s = pd.Series(x)
        return s.rolling(window_length, min_periods=1, center=True).mean().to_numpy()

    def argrelextrema(data, comparator, order=1, mode='clip'):
        res = []
        n = len(data)
        for i in range(order, n - order):
            val = data[i]
            is_extrema = True
            for j in range(1, order + 1):
                if not comparator(val, data[i - j]) or not comparator(val, data[i + j]):
                    is_extrema = False
                    break
            if is_extrema:
                res.append(i)
        return (np.array(res, dtype=int),)

from datetime import datetime, timedelta
import os
import time

from .modules.strategy import Strategy
from .modules import trading_pairs
from .settings import load_settings, get_pivot_params, HISTORY_DATA_DIR, BACKTEST_SUMMARY_DIR
from .modules.lot_size import get_lot_size

# Load global settings
settings = load_settings()

timeframes = {
    "M1": getattr(mt5, "TIMEFRAME_M1", 1),
    "M5": getattr(mt5, "TIMEFRAME_M5", 5),
    "M10": getattr(mt5, "TIMEFRAME_M10", 10),
    "M15": getattr(mt5, "TIMEFRAME_M15", 15),
    "M30": getattr(mt5, "TIMEFRAME_M30", 30),
    "H1": getattr(mt5, "TIMEFRAME_H1", 16385),
    "H4": getattr(mt5, "TIMEFRAME_H4", 16388),
    "D1": getattr(mt5, "TIMEFRAME_D1", 16408),
}
start_time = datetime(2024, 1, 1, 0, 0, 0)
end_time = datetime.now()


def initialize_mt5(silent=False):
    try:
        if not mt5.initialize():
            if not silent:
                print(f"MT5 initialization failed, error code = {mt5.last_error()}")
            return False
        return True
    except Exception as e:
        if not silent:
            print(f"MT5 initialization error: {e}")
        return False


def shutdown_mt5():
    try:
        mt5.shutdown()
    except Exception:
        pass


def _normalize_range(start, end):
    """Normalize start/end to naive pandas Timestamps, extending date-only end to 23:59:59."""
    s_ts = pd.Timestamp(start) if start is not None else None
    e_ts = pd.Timestamp(end) if end is not None else None
    if s_ts is not None and s_ts.tzinfo is not None:
        s_ts = s_ts.tz_convert(None)
    if e_ts is not None and e_ts.tzinfo is not None:
        e_ts = e_ts.tz_convert(None)
    if e_ts is not None and e_ts.hour == 0 and e_ts.minute == 0 and e_ts.second == 0 and e_ts.microsecond == 0:
        e_ts = e_ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return s_ts, e_ts


def _csv_covers_range(csv_path, start, end):
    """Return (covers_bool, df_min, df_max) checking if csv_path spans [start, end] by date."""
    df_t = pd.read_csv(csv_path, usecols=lambda c: c.lower() == "time")
    if df_t.empty:
        return False, None, None
    tcol = df_t.columns[0]
    times = pd.to_datetime(df_t[tcol], errors="coerce").dropna()
    if times.empty:
        return False, None, None
    if times.dt.tz is not None:
        times = times.dt.tz_convert(None)
    df_min = times.min()
    df_max = times.max()
    s_ts, e_ts = _normalize_range(start, end)
    now_ts = pd.Timestamp.now()
    eff_end = min(e_ts, now_ts) if e_ts is not None else None
    covers_start = (s_ts is None) or (df_min.normalize() <= s_ts.normalize())
    covers_end = (eff_end is None) or (df_max.normalize() >= eff_end.normalize())
    return (covers_start and covers_end), df_min, df_max


def _merge_and_save_csv(filename, df_new):
    """Merge newly fetched candles with existing CSV (if valid), deduplicate on time, and sort."""
    df_new = df_new.copy()
    df_new["time"] = pd.to_datetime(df_new["time"], errors="coerce")
    df_new = df_new.dropna(subset=["time"])
    # Drop legacy duplicate Volume.1 column if present
    if "Volume.1" in df_new.columns:
        df_new.drop(columns=["Volume.1"], inplace=True)
    if os.path.exists(filename) and os.path.getsize(filename) > 64:
        try:
            df_old = pd.read_csv(filename)
            tcol = next((c for c in df_old.columns if c.lower() == "time"), None)
            if tcol:
                if tcol != "time":
                    df_old.rename(columns={tcol: "time"}, inplace=True)
                if "Volume.1" in df_old.columns:
                    df_old.drop(columns=["Volume.1"], inplace=True)
                df_old["time"] = pd.to_datetime(df_old["time"], errors="coerce")
                df_old = df_old.dropna(subset=["time"])
                df_new = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            pass
    df_new.drop_duplicates(subset=["time"], keep="last", inplace=True)
    df_new.sort_values("time", inplace=True)
    df_new.to_csv(filename, index=False)


def get_historical_data(symbol, timeframe, timeframe_name, start, end, prefer_local=True):
    filename = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{timeframe_name}.csv")
    s_ts, e_ts = _normalize_range(start, end)

    # 1. Primary: Use local CSV ONLY if it covers the requested [start, end] date range
    if prefer_local and os.path.exists(filename) and os.path.getsize(filename) > 64:
        try:
            covers, df_min, df_max = _csv_covers_range(filename, s_ts, e_ts)
            if covers:
                print(f"[INFO] Using local CSV for {symbol} ({timeframe_name}): covers {df_min.date()} to {df_max.date()}.")
                return True
            print(
                f"[INFO] Local CSV for {symbol} ({timeframe_name}) covers "
                f"{df_min.date() if df_min is not None else 'N/A'} to {df_max.date() if df_max is not None else 'N/A'}, "
                f"missing requested range {s_ts.date() if s_ts is not None else 'N/A'} to {e_ts.date() if e_ts is not None else 'N/A'}. "
                f"Fetching from MetaTrader 5..."
            )
        except Exception as e:
            print(f"[WARN] Local CSV for {symbol} ({timeframe_name}) is invalid ({e}). Fetching from MT5.")
    else:
        print(f"[INFO] Local CSV not available for {symbol} ({timeframe_name}). Fetching from MetaTrader 5...")

    # 2. Fetch from MetaTrader 5
    if not initialize_mt5(silent=False):
        if os.path.exists(filename) and os.path.getsize(filename) > 64:
            print(f"[WARN] MT5 unavailable. Using existing local CSV as last resort for {symbol} ({timeframe_name}).")
            return True
        print(f"No data retrieved for {symbol}, error code = {mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'}")
        return False

    fetch_start = s_ts.to_pydatetime() if s_ts is not None else start
    fetch_end = e_ts.to_pydatetime() if e_ts is not None else end
    rates = None
    try:
        rates = mt5.copy_rates_range(symbol, timeframe, fetch_start, fetch_end)
        if (rates is None or len(rates) == 0) and hasattr(mt5, "copy_rates_from_pos"):
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 50000)
    except Exception as e:
        print(f"[WARN] MT5 copy_rates failed: {e}")

    if rates is None or len(rates) == 0:
        if os.path.exists(filename) and os.path.getsize(filename) > 64:
            print(f"[WARN] MT5 copy_rates returned no data. Falling back to existing local CSV for {symbol}.")
            return True
        print(f"No data retrieved for {symbol}, error code = {mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'}")
        return False

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")

    # Rename columns to capitalized casing expected by strategies and backtester
    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
    }
    if "tick_volume" in df.columns:
        rename_map["tick_volume"] = "Volume"
    elif "real_volume" in df.columns:
        rename_map["real_volume"] = "Volume"
    df.rename(columns=rename_map, inplace=True)

    _merge_and_save_csv(filename, df)
    print(
        f"[SUCCESS] Downloaded {len(df)} candles from MT5 "
        f"({df['time'].min().date()} to {df['time'].max().date()}) and saved to {filename}."
    )
    return True


def prep_data(symbol, timeframe_name, visualize=False, start=None, end=None):
    filename = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{timeframe_name}.csv")
    df = pd.read_csv(filename)
    tcol = next((c for c in df.columns if c.lower() == "time"), "time")
    df["time"] = pd.to_datetime(df[tcol])
    df.set_index("time", inplace=True)
    df.sort_index(inplace=True)

    s_ts, e_ts = _normalize_range(start, end)
    if s_ts is not None:
        df = df[df.index >= s_ts]
    if e_ts is not None:
        df = df[df.index <= e_ts]

    cols = ["Open", "High", "Low", "Close", "Volume"]
    if "spread" in df.columns:
        cols.append("spread")
    ohlcv_df = df[cols].copy()
    if "spread" not in ohlcv_df.columns:
        ohlcv_df["spread"] = 0.0

    if visualize:
        mpf.plot(ohlcv_df[["Open", "High", "Low", "Close", "Volume"]], type="candle", style="line", title=f"{symbol} {timeframe_name}", volume=True)
    return ohlcv_df


def clean_data(df, symbol, timeframe=None, visualize=False):
    polyorder, window_length, _, _ = get_pivot_params(settings, symbol, timeframe)
    close_prices = df["Close"].to_numpy()
    smoothed_close = savgol_filter(close_prices, window_length, polyorder)
    df["smoothed_close"] = smoothed_close
    if visualize:
        plt.figure(figsize=(10, 5))
        plt.plot(df.index, close_prices, label="Close Price")
        plt.plot(df.index, smoothed_close, label="Smoothed Close Price")
        plt.legend()
        plt.show()


def detect_pivot_points(df, symbol, timeframe=None, visualize=False):
    polyorder, window_length, order, source_key = get_pivot_params(settings, symbol, timeframe)
    print(f"[INFO] Pivots for {symbol} ({timeframe or 'default'}): polyorder={polyorder}, window_length={window_length}, order={order} (from {source_key})")
    smoothed_close = df["smoothed_close"].to_numpy()
    # CAUSALITY: savgol smoothing at bar t uses bars t +/- window_length//2,
    # and argrelextrema(order) needs `order` further smoothed bars, so a
    # pivot at bar t is only knowable at t + order + window_length//2.
    # Stamp Is_High/Is_Low at that confirmation bar (keeping the pivot
    # price) so no signal can use future candles. mode="clip" avoids
    # wrap-around leakage from the end of the series into its start.
    lag = int(order) + int(window_length) // 2
    highs = argrelextrema(smoothed_close, np.greater, mode="clip", order=order)[0]
    lows = argrelextrema(smoothed_close, np.less, mode="clip", order=order)[0]
    n = len(df)
    idx_str = (df["time"].astype(str).to_numpy() if "time" in df.columns
               else df.index.astype(str).to_numpy())
    for src, col, price_col in ((highs, "Is_High", "High"), (lows, "Is_Low", "Low")):
        vals = np.full(n, np.nan, dtype=np.float64)
        times = np.full(n, None, dtype=object)
        if len(src):
            valid = src[(src + lag) < n]
            j = valid + lag
            vals[j] = df[price_col].to_numpy(dtype=np.float64)[valid]
            times[j] = idx_str[valid]
        df[col] = vals
        df[f"{col}_Time"] = times
    if visualize:
        apd = [
            mpf.make_addplot(df["Is_High"], scatter=True, markersize=30, marker="^", color="g"),
            mpf.make_addplot(df["Is_Low"], scatter=True, markersize=30, marker="v", color="r"),
        ]
        mpf.plot(df, type="candle", addplot=apd, style="charles", title=f"{symbol} Pivots")


def get_htf_data(symbol, ltf_df, htf="H4"):
    """
    Load or resample Higher Timeframe (HTF) candles for multi-timeframe analysis.
    Checks for dedicated CSV in history_data, MT5, or resamples directly from ltf_df.
    """
    htf_clean = htf.upper()
    csv_path = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{htf_clean}.csv")
    df_htf = None
    if os.path.exists(csv_path):
        try:
            df_htf = pd.read_csv(csv_path)
            col_map = {col.lower(): col for col in df_htf.columns}
            time_col = col_map.get("time", "time")
            df_htf["time"] = pd.to_datetime(df_htf[time_col])
            df_htf.set_index("time", inplace=True)
            rename_map = {
                col_map.get("open", "open"): "Open",
                col_map.get("high", "high"): "High",
                col_map.get("low", "low"): "Low",
                col_map.get("close", "close"): "Close",
                col_map.get("tick_volume", col_map.get("volume", "tick_volume")): "Volume"
            }
            df_htf.rename(columns=rename_map, inplace=True)
            df_htf = df_htf[["Open", "High", "Low", "Close", "Volume"]].copy()
        except Exception as e:
            print(f"[WARN] Error reading {csv_path}: {e}")
            df_htf = None

    if df_htf is None or df_htf.empty:
        htf_rules = {
            "M10": "10min", "M15": "15min", "M30": "30min",
            "H1": "1h", "H2": "2h", "H4": "4h", "H8": "8h", "D1": "1D"
        }
        rule = htf_rules.get(htf_clean, "4h")
        df_htf = ltf_df[["Open", "High", "Low", "Close", "Volume"]].resample(rule).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()

    if len(df_htf) > 10:
        clean_data(df_htf, symbol, timeframe=htf_clean)
        detect_pivot_points(df_htf, symbol, timeframe=htf_clean)

    return df_htf


def detect_and_align_htf_order_blocks(ltf_df, htf_df):
    """
    Identifies 4H Break of Structure (BOS) and registers 4H Order Block (OB) demand/supply zones.
    Aligns active zones onto the Lower Timeframe (LTF) candles without lookahead bias.
    """
    ltf_df["in_htf_bull_ob"] = False
    ltf_df["htf_bull_ob_low"] = np.nan
    ltf_df["htf_bull_ob_high"] = np.nan

    ltf_df["in_htf_bear_ob"] = False
    ltf_df["htf_bear_ob_low"] = np.nan
    ltf_df["htf_bear_ob_high"] = np.nan

    if htf_df is None or len(htf_df) < 10:
        return ltf_df

    mask = htf_df["Is_High"].notna() | htf_df["Is_Low"].notna()
    htf_pivots = htf_df[mask].copy()
    if len(htf_pivots) < 4:
        return ltf_df

    htf_pivots["high_shift_0"] = htf_pivots["Is_High"]
    htf_pivots["low_shift_1"] = htf_pivots["Is_Low"].shift(1)
    htf_pivots["high_shift_2"] = htf_pivots["Is_High"].shift(2)

    htf_pivots["low_shift_0"] = htf_pivots["Is_Low"]
    htf_pivots["high_shift_1"] = htf_pivots["Is_High"].shift(1)
    htf_pivots["low_shift_2"] = htf_pivots["Is_Low"].shift(2)

    bull_htf = htf_pivots[
        htf_pivots["high_shift_0"].notna() &
        htf_pivots["low_shift_1"].notna() &
        htf_pivots["high_shift_2"].notna() &
        (htf_pivots["high_shift_0"] > htf_pivots["high_shift_2"]) &
        (htf_pivots["high_shift_0"] > htf_pivots["low_shift_1"]) &
        (htf_pivots["low_shift_1"] < htf_pivots["high_shift_2"])
    ]

    bear_htf = htf_pivots[
        htf_pivots["low_shift_0"].notna() &
        htf_pivots["high_shift_1"].notna() &
        htf_pivots["low_shift_2"].notna() &
        (htf_pivots["low_shift_0"] < htf_pivots["low_shift_2"]) &
        (htf_pivots["low_shift_0"] < htf_pivots["high_shift_1"]) &
        (htf_pivots["high_shift_1"] > htf_pivots["low_shift_2"])
    ]

    zones = []
    for t_idx, row in bull_htf.iterrows():
        l1 = row["low_shift_1"]
        h0 = row["high_shift_0"]
        rng = h0 - l1
        ob_low = l1
        ob_high = l1 + (rng * 0.382)
        zones.append({"time": t_idx, "type": "bull", "low": ob_low, "high": ob_high, "inval": ob_low})

    for t_idx, row in bear_htf.iterrows():
        h1 = row["high_shift_1"]
        l0 = row["low_shift_0"]
        rng = h1 - l0
        ob_high = h1
        ob_low = h1 - (rng * 0.382)
        zones.append({"time": t_idx, "type": "bear", "low": ob_low, "high": ob_high, "inval": ob_high})

    if not zones:
        return ltf_df

    zones.sort(key=lambda x: x["time"])

    ltf_times = ltf_df.index
    ltf_highs = ltf_df["High"].to_numpy()
    ltf_lows = ltf_df["Low"].to_numpy()

    in_bull = np.zeros(len(ltf_df), dtype=bool)
    bull_lows = np.full(len(ltf_df), np.nan)
    bull_highs = np.full(len(ltf_df), np.nan)

    in_bear = np.zeros(len(ltf_df), dtype=bool)
    bear_lows = np.full(len(ltf_df), np.nan)
    bear_highs = np.full(len(ltf_df), np.nan)

    active_bull_zones = []
    active_bear_zones = []
    z_idx = 0
    num_zones = len(zones)

    for i, t in enumerate(ltf_times):
        while z_idx < num_zones and zones[z_idx]["time"] <= t:
            z = zones[z_idx]
            if z["type"] == "bull":
                active_bull_zones.append(z)
            else:
                active_bear_zones.append(z)
            z_idx += 1

        hi = ltf_highs[i]
        lo = ltf_lows[i]

        rem_bull = []
        for bz in active_bull_zones:
            if lo < bz["inval"]:
                continue
            rem_bull.append(bz)
            if lo <= bz["high"] and hi >= bz["low"]:
                in_bull[i] = True
                bull_lows[i] = bz["low"]
                bull_highs[i] = bz["high"]
        active_bull_zones = rem_bull

        rem_bear = []
        for bz in active_bear_zones:
            if hi > bz["inval"]:
                continue
            rem_bear.append(bz)
            if hi >= bz["low"] and lo <= bz["high"]:
                in_bear[i] = True
                bear_lows[i] = bz["low"]
                bear_highs[i] = bz["high"]
        active_bear_zones = rem_bear

    ltf_df["in_htf_bull_ob"] = in_bull
    ltf_df["htf_bull_ob_low"] = bull_lows
    ltf_df["htf_bull_ob_high"] = bull_highs

    ltf_df["in_htf_bear_ob"] = in_bear
    ltf_df["htf_bear_ob_low"] = bear_lows
    ltf_df["htf_bear_ob_high"] = bear_highs

    return ltf_df


def _get_pending_entry_prices(symbol):
    """Return a set of entry prices for all currently pending orders on this symbol."""
    orders = mt5.orders_get(symbol=symbol)
    if orders is None:
        return set()
    return {o.price_open for o in orders}


def get_symbol_min_stop_distance(symbol, sample_price=None):
    """
    Get the minimum stop loss/take profit distance in price for the symbol.
    Queries MT5 if available; falls back gracefully to 0.0 if offline during backtest.
    """
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is not None:
            stops_level = symbol_info.trade_stops_level
            point = symbol_info.point
            return stops_level * point
    except Exception:
        pass
    return 0.0


def _compute_structure_trend(df, wing=2):
    """Causal Market Structure trend array (+1 HH/HL bull, -1 LH/LL bear, 0 neutral).
    Uses confirmed fractal swings only (swing at i is visible only from i + wing onward)."""
    from currency.modules.limit_confirmation import _swings
    n = len(df)
    trend = np.zeros(n, dtype=np.int8)
    swings = _swings(df, wing=wing)
    h1 = h2 = None
    l1 = l2 = None
    sw_i = 0
    cur_trend = 0
    for bar in range(n):
        updated = False
        while sw_i < len(swings) and swings[sw_i][0] <= bar:
            _, price, kind = swings[sw_i]
            if kind == "H":
                h2, h1 = h1, price
            else:
                l2, l1 = l1, price
            sw_i += 1
            updated = True
        if updated and h1 is not None and h2 is not None and l1 is not None and l2 is not None:
            if h1 > h2 and l1 > l2:
                cur_trend = 1
            elif h1 < h2 and l1 < l2:
                cur_trend = -1
            else:
                cur_trend = 0
        trend[bar] = cur_trend
    return trend


def get_symbol_spread_price(symbol, point_size=0.01, spread_points=None):
    """Return spread in price units.
    Uses explicit spread_points override when >= 0; otherwise queries live MT5
    tick (ask - bid) or symbol_info.spread * point; falls back to 0.0.
    """
    if spread_points is not None:
        try:
            sp = float(spread_points)
            if sp >= 0:
                return sp * point_size
        except (TypeError, ValueError):
            pass
    try:
        tick = mt5.symbol_info_tick(symbol)
        if tick is not None and getattr(tick, "ask", 0) > 0 and getattr(tick, "bid", 0) > 0:
            diff = float(tick.ask) - float(tick.bid)
            if diff >= 0:
                return diff
    except Exception:
        pass
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is not None and getattr(symbol_info, "spread", 0) > 0:
            return float(symbol_info.spread) * float(symbol_info.point or point_size)
    except Exception:
        pass
    return 0.0


def _parse_consolidation_filter(spec):
    """Parse consolidation_filter spec like 'chop_14_61.8' -> (period, max_chop) or None."""
    s = (spec or "off").strip().lower()
    if not s or s == "off":
        return None
    if s.startswith("chop_"):
        parts = s.split("_")
        try:
            period = max(2, min(200, int(parts[1]))) if len(parts) >= 2 else 14
            max_chop = max(10.0, min(95.0, float(parts[2]))) if len(parts) >= 3 else 61.8
            return period, max_chop
        except ValueError:
            return 14, 61.8
    return None


def _compute_consolidation_mask(df, period=14, max_chop=61.8):
    """Causal boolean mask where True means bar i is consolidating/choppy.

    Uses the scale-invariant Choppiness Index (CHOP) computed strictly from
    bars [i - period + 1 .. i]:
        CHOP = 100 * log10(sum(TR, period) / (max(High) - min(Low))) / log10(period)
    Bars with CHOP >= max_chop (or zero price range) are flagged True.
    """
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    period = max(2, int(period))
    if n < period + 1:
        return mask

    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    prev_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]

    tr_sum = pd.Series(tr).rolling(period).sum().to_numpy(dtype=float)
    hi_max = pd.Series(h).rolling(period).max().to_numpy(dtype=float)
    lo_min = pd.Series(l).rolling(period).min().to_numpy(dtype=float)
    span = hi_max - lo_min

    denom = np.log10(float(period))
    valid = np.isfinite(tr_sum) & np.isfinite(span)
    flat = valid & (span <= 1e-12)
    mask[flat] = True

    active = valid & (span > 1e-12) & (tr_sum > 0)
    chop = np.zeros(n, dtype=float)
    chop[active] = 100.0 * np.log10(np.maximum(tr_sum[active] / span[active], 1.0)) / denom
    mask[active & (chop >= float(max_chop))] = True
    return mask


_HTF_DELTA_MAP = {
    "M10": ("10min", pd.Timedelta(minutes=10)),
    "M15": ("15min", pd.Timedelta(minutes=15)),
    "M30": ("30min", pd.Timedelta(minutes=30)),
    "H1": ("1h", pd.Timedelta(hours=1)),
    "H2": ("2h", pd.Timedelta(hours=2)),
    "H4": ("4h", pd.Timedelta(hours=4)),
    "H8": ("8h", pd.Timedelta(hours=8)),
    "D1": ("1D", pd.Timedelta(days=1)),
}


def _parse_htf_bias(spec):
    """Parse htf_bias spec like 'H1_wing2', 'H4_wing3', or 'H1' -> (htf_tf, wing) or None."""
    s = (spec or "off").strip()
    if not s or s.lower() == "off":
        return None
    parts = s.upper().split("_WING")
    htf_tf = parts[0].strip()
    if htf_tf not in _HTF_DELTA_MAP:
        return None
    wing = 2
    if len(parts) >= 2:
        try:
            wing = max(1, min(50, int(parts[1])))
        except ValueError:
            wing = 2
    return htf_tf, wing


def _compute_htf_bias(ltf_df, symbol, htf_tf, wing=2):
    """Strictly causal Higher-Timeframe Market Structure bias aligned to ltf_df bars.

    Returns an int8 array of length len(ltf_df) with values:
      +1 = HTF bullish (HH/HL)
      -1 = HTF bearish (LH/LL)
       0 = neutral / warmup

    Zero lookahead: an HTF bar opening at T with duration D closes at T + D,
    so its confirmed structure bias is only visible to LTF bars with timestamp >= T + D.
    """
    n = len(ltf_df)
    aligned = np.zeros(n, dtype=np.int8)
    if n == 0 or htf_tf not in _HTF_DELTA_MAP:
        return aligned

    rule, delta = _HTF_DELTA_MAP[htf_tf]
    ltf_idx = ltf_df.index
    if ltf_idx.tz is not None:
        ltf_idx = ltf_idx.tz_convert(None)

    df_htf = None
    # Load dedicated HTF CSV if available for deep pre-window warmup, then merge resampled LTF tail
    if symbol:
        csv_path = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{htf_tf}.csv")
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
                # Check if CSV overlaps the LTF period; keep history up to ltf end for warmup
                if len(tmp) > 0 and tmp.index[0] <= ltf_idx[-1] and tmp.index[-1] >= ltf_idx[0]:
                    df_htf = tmp[tmp.index <= ltf_idx[-1]].copy()
            except Exception:
                df_htf = None

    # Always resample LTF as well (either primary or to cover any tail beyond HTF CSV)
    ltf_work = ltf_df[["Open", "High", "Low", "Close"]].copy()
    ltf_work.index = ltf_idx
    resampled = ltf_work.resample(rule, label="left", closed="left").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()

    if df_htf is None or df_htf.empty:
        df_htf = resampled
    elif not resampled.empty:
        # Combine pre-window CSV warmup + exact resampled bars
        pre = df_htf[df_htf.index < resampled.index[0]]
        df_htf = pd.concat([pre, resampled]).sort_index()
        df_htf = df_htf[~df_htf.index.duplicated(keep="last")]

    if len(df_htf) < 2 * wing + 3:
        return aligned

    htf_trend = _compute_structure_trend(df_htf, wing=wing)
    # Causal close time of each HTF candle: open_time + delta
    htf_close_ns = (df_htf.index + delta).asi8
    ltf_ns = ltf_idx.asi8
    pos = np.searchsorted(htf_close_ns, ltf_ns, side="right") - 1
    valid = pos >= 0
    aligned[valid] = htf_trend[pos[valid]]
    return aligned


def combine_trend_filters(ltf_trend, htf_trend):
    """Combine optional LTF and HTF int8 trend arrays into a single bias array.
    When both are active, returns +1 only when both are +1, -1 only when both are -1, else 0."""
    if ltf_trend is None:
        return htf_trend
    if htf_trend is None:
        return ltf_trend
    out = np.zeros_like(ltf_trend, dtype=np.int8)
    out[(ltf_trend == 1) & (htf_trend == 1)] = 1
    out[(ltf_trend == -1) & (htf_trend == -1)] = -1
    return out


def run_strategy(df, plot_df, RR, initial_balance, risk_amount, risk_type, symbol, live_trading=False, max_pending_bars=96, market_entry=False, trend_filter="off", trailing_sl="off", allow_tight_sl=False, spread_points=None, consolidation_filter="off", htf_bias="off"):
    # Try querying account info. If MT5 is offline/uninitialized, fall back to initial_balance
    balance = initial_balance
    if live_trading:
        try:
            balance = mt5.account_info().balance
        except Exception:
            pass

    risk_type_raw = str(risk_type or "fixed").strip().lower()
    risk_type_norm = "percentage" if risk_type_raw in ("percentage", "percent", "pct", "%") else "fixed"

    def _calc_trade_risk(cur_balance):
        if risk_type_norm == "percentage":
            return max(0.0, float(cur_balance) * (float(risk_amount) / 100.0))
        return max(0.0, float(risk_amount))

    wins, losses, neither = 0, 0, 0
    trend_filtered = 0
    htf_filtered = 0
    consolidation_filtered = 0
    skipped_tight_sl = 0
    skipped_spread_sl = 0
    results = []
    balance_history = []

    desired_pending_patterns = []

    high_arr = df["High"].to_numpy()
    low_arr = df["Low"].to_numpy()

    trend_filter = (trend_filter or "off").strip().lower()
    trailing_sl = (trailing_sl or "off").strip().lower()
    consolidation_filter = (consolidation_filter or "off").strip().lower()
    htf_bias = (htf_bias or "off").strip()
    structure_trend = None
    if trend_filter.startswith("ms_wing"):
        try:
            wing_val = int(trend_filter.replace("ms_wing", ""))
        except ValueError:
            wing_val = 2
        structure_trend = _compute_structure_trend(df, wing=max(1, wing_val))

    htf_trend = None
    htf_parsed = _parse_htf_bias(htf_bias)
    if htf_parsed is not None:
        htf_trend = _compute_htf_bias(df, symbol, htf_parsed[0], wing=htf_parsed[1])

    consolidation_mask = None
    cons_parsed = _parse_consolidation_filter(consolidation_filter)
    if cons_parsed is not None:
        consolidation_mask = _compute_consolidation_mask(df, period=cons_parsed[0], max_chop=cons_parsed[1])
    
    from currency.modules.strategy_utils import infer_point_size
    point_size = infer_point_size(symbol, sample_price=float(low_arr[0]) if len(low_arr) else None)
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is not None:
            point_size = symbol_info.point
        elif live_trading:
            raise RuntimeError(f"[ERROR] Symbol info for {symbol} could not be retrieved from MetaTrader 5. The bot must be fully online.")
    except Exception as e:
        if live_trading:
            raise e
        point_size = infer_point_size(symbol, sample_price=float(low_arr[0]) if len(low_arr) else None)
        
    raw_spreads = df["spread"].to_numpy(dtype=float) if "spread" in df.columns else np.zeros_like(low_arr, dtype=float)
    if spread_points is not None:
        try:
            sp_override = max(0.0, float(spread_points)) * point_size
            spread_arr = np.full_like(low_arr, sp_override, dtype=float)
        except (TypeError, ValueError):
            spread_arr = raw_spreads * point_size
    else:
        spread_arr = raw_spreads * point_size
        # If historical CSV has zero spread everywhere, fall back to live MT5 spread when connected
        if len(spread_arr) > 0 and not np.any(spread_arr > 0):
            live_sp = get_symbol_spread_price(symbol, point_size=point_size)
            if live_sp > 0:
                spread_arr = np.full_like(low_arr, live_sp, dtype=float)

    index_arr = df.index
 
    min_stop_dist = get_symbol_min_stop_distance(symbol)

    for trade in plot_df.itertuples():
        entry_price = float(trade.Entry)
        stop_loss = float(trade.Stop_Loss)
        take_profit = float(trade.Take_Profit)
        occurrence_time = trade.Occurence

        try:
            occ_loc = index_arr.get_loc(occurrence_time)
        except KeyError:
            neither += 1
            continue

        is_buy = stop_loss < entry_price
        entry_spread = float(spread_arr[occ_loc]) if occ_loc < len(spread_arr) else 0.0

        # Account for spread on BUY market entries (OHLC is Bid; BUY fills at Ask = Bid + spread)
        if market_entry and is_buy and entry_spread > 0:
            entry_price = entry_price + entry_spread

        # Validate stop loss distance (including spread so SL is not already crossed on entry)
        sl_dist = (entry_price - stop_loss) if is_buy else (stop_loss - entry_price)
        if sl_dist <= 0:
            skipped_spread_sl += 1
            continue
        effective_min_stop = min_stop_dist if not allow_tight_sl else 0.0
        if not allow_tight_sl and sl_dist < effective_min_stop:
            skipped_tight_sl += 1
            continue
        if not is_buy and entry_spread > 0 and sl_dist <= entry_spread:
            skipped_spread_sl += 1
            continue

        # Causal Market Structure trend filter evaluated strictly at signal bar (occ_loc)
        if structure_trend is not None:
            t_bias = structure_trend[occ_loc]
            trend_ok = (t_bias == 1) if is_buy else (t_bias == -1)
            if not trend_ok:
                trend_filtered += 1
                continue

        # Strictly causal Higher-Timeframe (HTF) bias filter evaluated at signal bar (occ_loc)
        if htf_trend is not None:
            h_bias = htf_trend[occ_loc]
            htf_ok = (h_bias == 1) if is_buy else (h_bias == -1)
            if not htf_ok:
                htf_filtered += 1
                continue

        # Causal Consolidation (Choppiness Index) filter evaluated at signal bar (occ_loc)
        if consolidation_mask is not None and consolidation_mask[occ_loc]:
            consolidation_filtered += 1
            continue

        if market_entry:
            # Market entry fills immediately at the signal bar's open (occ_loc)
            post_high = high_arr[occ_loc:]
            post_low = low_arr[occ_loc:]
            post_spread = spread_arr[occ_loc:]
            if is_buy:
                sl_mask = post_low <= stop_loss
                tp_mask = post_high >= take_profit
            else:
                sl_mask = (post_high + post_spread) >= stop_loss
                tp_mask = (post_low + post_spread) <= take_profit
        else:
            # Vectorized: search for limit entry, SL, TP after occurrence
            future_high = high_arr[occ_loc + 1:]
            future_low = low_arr[occ_loc + 1:]
            future_spread = spread_arr[occ_loc + 1:]

            if is_buy:
                entry_mask = (future_low + future_spread) <= entry_price
            else:
                entry_mask = future_high >= entry_price

            # Pending-order expiry: a limit entry that has not filled within
            # max_pending_bars is cancelled (stale order block), instead of
            # filling days/weeks later at a level that no longer means anything.
            # max_pending_bars <= 0 or None means: never expire.
            _expiry = max_pending_bars if (max_pending_bars and max_pending_bars > 0) else None
            expired = False
            if _expiry and entry_mask.any() and int(entry_mask.argmax()) >= _expiry:
                expired = True
                entry_mask = entry_mask.copy()
                entry_mask[:] = False
            elif _expiry and not entry_mask.any() and len(future_high) > _expiry:
                expired = True

            # Invalidation: if price crosses the stop-loss level before the
            # entry fills, the setup is dead -- cancel instead of filling into
            # a broken structure.
            invalidated = False
            if entry_mask.any():
                ep0 = int(entry_mask.argmax())
                if ep0 > 0:
                    pre_high = future_high[:ep0]
                    pre_low = future_low[:ep0]
                    pre_spread = future_spread[:ep0]
                    if is_buy:
                        invalidated = bool((pre_low <= stop_loss).any())
                    else:
                        invalidated = bool(((pre_high + pre_spread) >= stop_loss).any())
                if invalidated:
                    entry_mask = entry_mask.copy()
                    entry_mask[:] = False

            if not entry_mask.any():
                neither += 1
                if live_trading and not expired and not invalidated:
                    desired_pending_patterns.append({
                        "Occurrence": occurrence_time,
                        "Entry": entry_price,
                        "Stop_Loss": stop_loss,
                        "Take_Profit": take_profit,
                    })
                results.append({
                    "Occurrence": occurrence_time, "Entry": entry_price,
                    "Stop_Loss": stop_loss, "Take_Profit": take_profit,
                    "Result": "Expired" if expired else ("Invalidated" if invalidated else "Pending"),
                    "Balance": balance,
                })
                balance_history.append({"Occurrence": occurrence_time, "Balance": balance})
                continue

            entry_pos = entry_mask.argmax()
            post_high = future_high[entry_pos:]
            post_low = future_low[entry_pos:]
            post_spread = future_spread[entry_pos:]

            if is_buy:
                sl_mask = post_low <= stop_loss
                tp_mask = post_high >= take_profit
            else:
                sl_mask = (post_high + post_spread) >= stop_loss
                tp_mask = (post_low + post_spread) <= take_profit

            if len(tp_mask) > 0:
                tp_mask = tp_mask.copy()
                tp_mask[0] = False  # fill candle: TP touch order vs fill is unknown
        trade_risk = _calc_trade_risk(balance)
        pnl_r = 0.0
        if trailing_sl != "off":
            # Strictly causal bar-by-bar trailing SL simulation:
            # 1) Check open gap past cur_sl first, then SL/TP against cur_sl.
            # 2) Advance cur_sl using bar CLOSE only (never intra-bar High/Low wicks)
            #    so cur_sl can never unrealistically jump past where price closed.
            risk_dist = abs(entry_price - stop_loss)
            cur_sl = stop_loss
            result = "Pending"
            exit_px = None
            open_arr = df["Open"].to_numpy(dtype=float)
            close_arr = df["Close"].to_numpy(dtype=float)
            post_start_idx = occ_loc if market_entry else (occ_loc + 1 + entry_pos)
            post_open = open_arr[post_start_idx:]
            post_close = close_arr[post_start_idx:]
            n_post = len(post_high)
            start_tp = 0 if market_entry else 1  # limit fill bar: skip same-bar TP ambiguity
            for k in range(n_post):
                sp_k = post_spread[k]
                if is_buy:
                    if k > 0 and post_open[k] <= cur_sl:
                        exit_px = float(post_open[k])
                        result = "TSL" if exit_px > entry_price else ("BE" if abs(exit_px - entry_price) <= max(risk_dist * 1e-6, 1e-9) else "SL")
                        break
                    hit_sl = post_low[k] <= cur_sl
                    hit_tp = (k >= start_tp) and (post_high[k] >= take_profit)
                else:
                    if k > 0 and (post_open[k] + sp_k) >= cur_sl:
                        exit_px = float(post_open[k] + sp_k)
                        result = "TSL" if exit_px < entry_price else ("BE" if abs(exit_px - entry_price) <= max(risk_dist * 1e-6, 1e-9) else "SL")
                        break
                    hit_sl = (post_high[k] + sp_k) >= cur_sl
                    hit_tp = (k >= start_tp) and ((post_low[k] + sp_k) <= take_profit)

                if hit_sl:
                    exit_px = cur_sl
                    if abs(cur_sl - entry_price) <= max(risk_dist * 1e-6, 1e-9):
                        result = "BE"
                    elif (is_buy and cur_sl > entry_price) or (not is_buy and cur_sl < entry_price):
                        result = "TSL"
                    else:
                        result = "SL"
                    break
                if hit_tp:
                    exit_px = take_profit
                    result = "TP"
                    break

                # Update trailing SL for subsequent bars using bar CLOSE (zero intra-bar lookahead)
                if risk_dist > 0:
                    if is_buy:
                        fav = post_close[k] - entry_price
                        if trailing_sl == "be_1r" and fav >= risk_dist:
                            cur_sl = max(cur_sl, entry_price)
                        elif trailing_sl == "trail_1r" and fav >= risk_dist:
                            cur_sl = max(cur_sl, post_close[k] - risk_dist)
                        elif trailing_sl == "trail_0.5r" and fav >= 0.5 * risk_dist:
                            cur_sl = max(cur_sl, post_close[k] - 0.5 * risk_dist)
                    else:
                        fav = entry_price - (post_close[k] + sp_k)
                        if trailing_sl == "be_1r" and fav >= risk_dist:
                            cur_sl = min(cur_sl, entry_price)
                        elif trailing_sl == "trail_1r" and fav >= risk_dist:
                            cur_sl = min(cur_sl, (post_close[k] + sp_k) + risk_dist)
                        elif trailing_sl == "trail_0.5r" and fav >= 0.5 * risk_dist:
                            cur_sl = min(cur_sl, (post_close[k] + sp_k) + 0.5 * risk_dist)

            if exit_px is None:
                neither += 1
            else:
                pnl_r = ((exit_px - entry_price) if is_buy else (entry_price - exit_px)) / max(risk_dist, 1e-12)
                balance += trade_risk * pnl_r
                if result == "TP" or (result == "TSL" and pnl_r > 0):
                    wins += 1
                elif result == "SL" or pnl_r < 0:
                    losses += 1
                else:
                    neither += 1
        else:
            sl_pos = sl_mask.argmax() if sl_mask.any() else len(post_high)
            tp_pos = tp_mask.argmax() if tp_mask.any() else len(post_low)

            if sl_mask.any() and sl_pos <= tp_pos:
                pnl_r = -1.0
                balance -= trade_risk
                result = "SL"
                losses += 1
            elif tp_mask.any():
                # Pay the trade's ACTUAL reward:risk (TP distance / SL distance),
                # not the fixed RR parameter -- strategies that target liquidity
                # pools have variable RR, and paying fixed RR inflates results.
                actual_rr = abs(take_profit - entry_price) / max(abs(entry_price - stop_loss), 1e-12)
                pnl_r = actual_rr
                balance += trade_risk * actual_rr
                result = "TP"
                wins += 1
            else:
                result = "Pending"
                neither += 1

        results.append({
            "Occurrence": occurrence_time, "Entry": entry_price,
            "Stop_Loss": stop_loss, "Take_Profit": take_profit,
            "Result": result, "Balance": balance,
            "Initial_Balance": float(initial_balance),
            "Risk_Type": risk_type_norm,
            "Risk_Amount": float(risk_amount),
            "Risk_Dollars": round(trade_risk, 4),
            "Pnl_R": round(pnl_r, 6),
        })
        balance_history.append({"Occurrence": occurrence_time, "Balance": balance})

    if trend_filtered > 0:
        print(f"[INFO] Trend filter ({trend_filter}) skipped {trend_filtered} counter-trend signal(s) on {symbol}.")
    if htf_filtered > 0:
        print(f"[INFO] HTF bias filter ({htf_bias}) skipped {htf_filtered} counter-HTF signal(s) on {symbol}.")
    if consolidation_filtered > 0:
        print(f"[INFO] Consolidation filter ({consolidation_filter}) skipped {consolidation_filtered} choppy signal(s) on {symbol}.")
    if skipped_tight_sl > 0:
        print(f"[INFO] Tight-SL filter skipped {skipped_tight_sl} signal(s) on {symbol} (< min {min_stop_dist:.5f}).")
    if skipped_spread_sl > 0:
        print(f"[INFO] Spread filter skipped {skipped_spread_sl} signal(s) on {symbol} (SL inside spread).")

    if live_trading:
        _reconcile_pending_orders(
            symbol, desired_pending_patterns, risk_amount, risk_type_norm, balance,
            allow_tight_sl=allow_tight_sl, spread_points=spread_points,
        )

    return pd.DataFrame(results), wins, losses, neither


def _place_pending_order(symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance, allow_tight_sl=False, spread_points=None):
    try:
        is_buy = stop_loss < entry_price
        point = 0.01
        try:
            s_info = mt5.symbol_info(symbol)
            if s_info is not None and getattr(s_info, "point", 0) > 0:
                point = float(s_info.point)
        except Exception:
            pass

        min_stop_dist = get_symbol_min_stop_distance(symbol)
        live_spread = get_symbol_spread_price(symbol, point_size=point, spread_points=spread_points)
        required_dist = max(min_stop_dist, live_spread) + point
        sl_dist = abs(entry_price - stop_loss)

        if sl_dist < required_dist:
            if allow_tight_sl:
                orig_rr = abs(take_profit - entry_price) / max(sl_dist, 1e-12)
                if is_buy:
                    stop_loss = entry_price - required_dist
                    take_profit = entry_price + max(required_dist, required_dist * orig_rr)
                else:
                    stop_loss = entry_price + required_dist
                    take_profit = entry_price - max(required_dist, required_dist * orig_rr)
                print(
                    f"[INFO] Scalp tight SL widened for live MT5 {symbol} @ {entry_price:.5f}: "
                    f"SL dist {sl_dist:.5f} -> {required_dist:.5f} (min_stop={min_stop_dist:.5f}, spread={live_spread:.5f})"
                )
            else:
                print(
                    f"[INFO] Skipping live order for {symbol} @ {entry_price:.5f}: "
                    f"SL dist {sl_dist:.5f} < required {required_dist:.5f} (min_stop={min_stop_dist:.5f}, spread={live_spread:.5f})"
                )
                return

        volume = get_lot_size(
            risk_amount=risk_amount,
            stop_loss=stop_loss,
            account_currency="USD",
            symbol=symbol,
            risk_type=risk_type,
            account_balance=balance,
            entry_price=entry_price,
        )
        if volume is None:
            print(f"Could not calculate lot size for {symbol} @ {entry_price}. Skipping.")
            return

        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": symbol,
            "volume": volume,
            "type": mt5.ORDER_TYPE_BUY_LIMIT if is_buy else mt5.ORDER_TYPE_SELL_LIMIT,
            "price": entry_price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": 20,
            "magic": 0,
            "comment": "Echelnet Bot",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(request)
        if res is None:
            print(f"Failed to place order for {symbol} @ {entry_price}: no response from MT5.")
            return
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Failed to place order for {symbol} @ {entry_price}: retcode={res.retcode}")
    except Exception as e:
        print(f"[ERROR] Exception during order placement for {symbol} @ {entry_price}: {e}")


def _reconcile_pending_orders(symbol, desired_pending_patterns, risk_amount, risk_type, balance, allow_tight_sl=False, spread_points=None):
    """
    Reconciles pending limit orders on MetaTrader 5 with the desired recent patterns.
    Implements a FIFO queue logic where new patterns displace oldest active ones,
    while empty slots are filled from the oldest inactive stored pending patterns.
    Everything is adjustable live, and TP/SL are checked to ensure active orders stay up to date.
    """
    # 1. Reload global settings dynamically to pick up live adjustments
    live_settings = load_settings()
    
    # 2. Get live customizable limits from settings
    # Default: max 5 active pending orders per symbol
    max_pending = live_settings.get("max_pending_orders", 5)
    # Default: max age of 48 hours for a pending pattern
    max_age_hours = live_settings.get("max_pending_order_age_hours", 48)

    # Check per-symbol overrides if present
    sym_cfg = live_settings.get(symbol, {})
    if isinstance(sym_cfg, dict):
        max_pending = sym_cfg.get("max_pending_orders", max_pending)
        max_age_hours = sym_cfg.get("max_pending_order_age_hours", max_age_hours)

    print(f"[RECONCILE] Running pending order reconciliation for {symbol} (Limit: {max_pending} slots, Max Age: {max_age_hours}h)...")

    # 3. Filter desired patterns to keep only those within the allowed max age
    now = datetime.now()
    recent_patterns = []
    for p in desired_pending_patterns:
        occ = p.get("Occurrence")
        # Ensure occurrence time is a naive datetime object for timezone comparison
        if isinstance(occ, str):
            try:
                occ_dt = pd.to_datetime(occ)
            except Exception:
                occ_dt = now
        else:
            occ_dt = occ
        
        if hasattr(occ_dt, "tzinfo") and occ_dt.tzinfo is not None:
            occ_dt = occ_dt.replace(tzinfo=None)
            
        age = now - occ_dt
        if age <= timedelta(hours=max_age_hours):
            recent_patterns.append(p)

    # Ensure chronological order (oldest to newest)
    recent_patterns.sort(key=lambda x: x.get("Occurrence"))

    # 4. Fetch current pending orders on MetaTrader 5 for this symbol
    active_orders = mt5.orders_get(symbol=symbol)
    if active_orders is None:
        active_orders = []
        
    # Only manage active pending orders placed by this bot
    bot_active_orders = [o for o in active_orders if o.comment == "Echelnet Bot"]

    # 5. Cancel any active order on MT5 that is NO LONGER in our recent_patterns at all
    # (e.g. because it was filled, hit SL/TP, or is older than max_age_hours)
    valid_active_orders = []
    for order in bot_active_orders:
        matched = False
        for p in recent_patterns:
            if abs(order.price_open - float(p["Entry"])) < 1e-5:
                matched = True
                break
        if not matched:
            print(f"[RECONCILE] Cancelling invalidated pending order for {symbol} @ price {order.price_open} (Ticket: {order.ticket})")
            cancel_request = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order": order.ticket
            }
            res = mt5.order_send(cancel_request)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                err_code = mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'
                print(f"[RECONCILE] Failed to cancel order {order.ticket}: {err_code}")
        else:
            valid_active_orders.append(order)

    # 6. Check if TP and SL are up-to-date for the remaining active orders
    # If not, cancel the outdated active order so it will be replaced with updated TP/SL!
    up_to_date_active_orders = []
    for order in valid_active_orders:
        tp_sl_correct = False
        for p in recent_patterns:
            if abs(order.price_open - float(p["Entry"])) < 1e-5:
                # Check stop loss and take profit (floating point check within a small epsilon)
                sl_match = abs(order.sl - float(p["Stop_Loss"])) < 1e-5
                tp_match = abs(order.tp - float(p["Take_Profit"])) < 1e-5
                if sl_match and tp_match:
                    tp_sl_correct = True
                break
        
        if not tp_sl_correct:
            print(f"[RECONCILE] Cancelling pending order with outdated TP/SL for {symbol} @ price {order.price_open} (Ticket: {order.ticket})")
            cancel_request = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order": order.ticket
            }
            res = mt5.order_send(cancel_request)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                err_code = mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'
                print(f"[RECONCILE] Failed to cancel outdated order {order.ticket}: {err_code}")
        else:
            up_to_date_active_orders.append(order)

    # Update active count (K) based on the remaining up-to-date active orders
    K = len(up_to_date_active_orders)

    # 7. Check if there is a brand-new pattern in our recent list
    # A pattern is "brand-new" if it occurred within the last 15 minutes and is not currently active on MT5
    new_pattern_to_place = None
    if recent_patterns:
        newest_p = recent_patterns[-1]
        occ_dt = newest_p.get("Occurrence")
        if hasattr(occ_dt, "tzinfo") and occ_dt.tzinfo is not None:
            occ_dt = occ_dt.replace(tzinfo=None)
        
        # Check if the newest pattern occurred within the last 15 minutes
        if now - occ_dt <= timedelta(minutes=15):
            # Check if it is not already active
            is_active = False
            for order in up_to_date_active_orders:
                if abs(order.price_open - float(newest_p["Entry"])) < 1e-5:
                    is_active = True
                    break
            if not is_active:
                new_pattern_to_place = newest_p

    # 8. Place the brand-new pattern (if any) with displacement if slots are exceeded
    if new_pattern_to_place:
        entry_price = float(new_pattern_to_place["Entry"])
        stop_loss = float(new_pattern_to_place["Stop_Loss"])
        take_profit = float(new_pattern_to_place["Take_Profit"])
        
        if K >= max_pending:
            # Slots exceeded: find the oldest active order on MT5 that is in recent_patterns
            # We want to cancel/displace it to make room!
            oldest_active_order = None
            for p in recent_patterns:
                # Iterate chronologically (oldest pattern first)
                for order in up_to_date_active_orders:
                    if abs(order.price_open - float(p["Entry"])) < 1e-5:
                        oldest_active_order = order
                        break
                if oldest_active_order:
                    break
            
            if oldest_active_order:
                print(f"[RECONCILE] Active slot limit {max_pending} exceeded. "
                      f"Displacing oldest active order for {symbol} @ price {oldest_active_order.price_open} (Ticket: {oldest_active_order.ticket})")
                cancel_request = {
                    "action": mt5.TRADE_ACTION_REMOVE,
                    "order": oldest_active_order.ticket
                }
                res = mt5.order_send(cancel_request)
                if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
                    # Update active orders list and count
                    up_to_date_active_orders = [o for o in up_to_date_active_orders if o.ticket != oldest_active_order.ticket]
                    K = len(up_to_date_active_orders)
                else:
                    err_code = mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'
                    print(f"[RECONCILE] Failed to displace oldest active order: {err_code}")
        
        # Place the new pattern!
        if K < max_pending:
            print(f"[RECONCILE] Placing brand-new pending order for {symbol} @ price {entry_price}")
            _place_pending_order(
                symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance,
                allow_tight_sl=allow_tight_sl, spread_points=spread_points,
            )
            
            # Re-fetch active orders to ensure up_to_date_active_orders list is fresh
            active_orders = mt5.orders_get(symbol=symbol)
            if active_orders is None:
                active_orders = []
            up_to_date_active_orders = [o for o in active_orders if o.comment == "Echelnet Bot"]
            K = len(up_to_date_active_orders)

    # 9. Fill any remaining empty slots starting from the oldest inactive recent patterns
    if K < max_pending:
        for p in recent_patterns:
            entry_price = float(p["Entry"])
            stop_loss = float(p["Stop_Loss"])
            take_profit = float(p["Take_Profit"])
            
            # Check if this pattern is already active on MT5
            already_active = False
            for order in up_to_date_active_orders:
                if abs(order.price_open - entry_price) < 1e-5:
                    already_active = True
                    break
                    
            if not already_active:
                print(f"[RECONCILE] Filling empty slot. Placing stored pending order for {symbol} @ price {entry_price}")
                _place_pending_order(
                    symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance,
                    allow_tight_sl=allow_tight_sl, spread_points=spread_points,
                )
                K += 1
                if K >= max_pending:
                    break

    print(f"[RECONCILE] Reconciliation complete. Active pending orders on MT5 for {symbol}: {K}/{max_pending}")


def analyze_symbol(symbol, live_trading=False, config=None):
    global settings
    settings = load_settings()

    if config is None:
        config = {}

    summary_results = []
    strategies = [config.get("strategy", "Structure2")]
    
    tf_param = config.get("timeframe", "M5")
    if isinstance(tf_param, str):
        tf_clean = tf_param.strip()
        if tf_clean.lower() in ["all", "all timeframes", "all_timeframes"]:
            timeframe_list = ["M1", "M5", "M10", "M15", "M30", "H1", "H4", "D1"]
        elif "," in tf_clean:
            timeframe_list = [t.strip() for t in tf_clean.split(",") if t.strip()]
        else:
            timeframe_list = [tf_clean]
    elif isinstance(tf_param, (list, tuple)):
        timeframe_list = list(tf_param)
    else:
        timeframe_list = ["M5"]

    tf_map = {
        "M1": getattr(mt5, "TIMEFRAME_M1", 1),
        "M5": getattr(mt5, "TIMEFRAME_M5", 5),
        "M10": getattr(mt5, "TIMEFRAME_M10", 10),
        "M15": getattr(mt5, "TIMEFRAME_M15", 15),
        "M30": getattr(mt5, "TIMEFRAME_M30", 30),
        "H1": getattr(mt5, "TIMEFRAME_H1", 16385),
        "H4": getattr(mt5, "TIMEFRAME_H4", 16388),
        "D1": getattr(mt5, "TIMEFRAME_D1", 16408),
    }

    start = config.get("start_time", start_time)
    end = config.get("end_time", end_time)

    for timeframe_name in timeframe_list:
        timeframe = tf_map.get(timeframe_name, getattr(mt5, "TIMEFRAME_M5", 5))

        prefer_local = config.get("prefer_local_csv", True)
        if not get_historical_data(symbol, timeframe, timeframe_name, start, end, prefer_local=prefer_local):
            print(f"Skipping {symbol} {timeframe_name} — no data available.")
            continue

        try:
            df = prep_data(symbol, timeframe_name, start=start, end=end)
            if df.empty:
                print(f"[WARN] No candles found for {symbol} {timeframe_name} in range {start} to {end}. Skipping.")
                continue
            clean_data(df, symbol, timeframe=timeframe_name)
            detect_pivot_points(df, symbol, timeframe=timeframe_name)
        except Exception as e:
            print(f"[ERROR] Failed preparing data for {symbol} {timeframe_name}: {e}")
            continue

        for strategy_name in strategies:
            if strategy_name in ("Structure2_MTF", "AMD_MTF") or config.get("mtf", False):
                htf_name = config.get("htf", "H4" if strategy_name == "Structure2_MTF" else "H1")
                htf_df = get_htf_data(symbol, df, htf=htf_name)
                if strategy_name == "Structure2_MTF":
                    detect_and_align_htf_order_blocks(df, htf_df)

            rr = config.get("rr", 5.0)

            # Custom strategies (created in the web Strategy Lab) take priority
            custom_def = None
            try:
                from custom_strategies.engine import get_custom_strategy, generate_signals, get_strategy_params_for
                custom_def = get_custom_strategy(strategy_name)
            except Exception:
                custom_def = None

            if custom_def is not None:
                plot_df = generate_signals(
                    custom_def, df, rr=rr,
                    params=get_strategy_params_for(strategy_name, symbol, timeframe_name),
                )
            else:
                strategy = Strategy(df, symbol=symbol, timeframe=timeframe_name)
                if not hasattr(strategy, strategy_name):
                    print(f"[WARN] Strategy {strategy_name} not found on Strategy class.")
                    continue

                if strategy_name == "Structure2_MTF":
                    plot_df = strategy.Structure2_MTF(RR=rr, htf=config.get("htf", "H4"))
                elif strategy_name == "AMD_MTF":
                    plot_df = strategy.AMD_MTF(RR=rr, htf=config.get("htf", "H1"))
                else:
                    plot_df = getattr(strategy, strategy_name)(RR=rr)

            # Filter allowed setup direction (Both, Buys Only, Sells Only)
            direction = config.get("direction", "Both")
            if not plot_df.empty:
                if direction == "Buys Only":
                    plot_df = plot_df[plot_df["Stop_Loss"] < plot_df["Entry"]].copy()
                elif direction == "Sells Only":
                    plot_df = plot_df[plot_df["Stop_Loss"] > plot_df["Entry"]].copy()

            initial_balance = config.get("initial_balance", 1000.0)
            risk_amount = config.get("risk_amount", 25.0)
            risk_type = config.get("risk_type", "fixed")
            # Pending-entry expiry in candles; 0/None = never expire.
            max_pending_bars = config.get("max_pending_bars", 96)
            trend_filter = config.get("trend_filter", "off")
            trailing_sl = config.get("trailing_sl", "off")
            consolidation_filter = config.get("consolidation_filter", "off")
            htf_bias = config.get("htf_bias", "off")
            tight_sl_mode = str(config.get("allow_tight_sl", "auto") or "auto").strip().lower()
            is_scalper = "scalp" in strategy_name.lower()
            if tight_sl_mode in ("true", "1", "yes", "always", "on"):
                allow_tight_sl = True
            elif tight_sl_mode in ("false", "0", "no", "strict", "off"):
                allow_tight_sl = False
            else:
                allow_tight_sl = is_scalper
            spread_points = config.get("spread_points", None)

            from currency.modules.strategy_registry import is_market_entry_strategy
            backtest_results_df, wins, losses, neither = run_strategy(
                df, plot_df, RR=rr, initial_balance=initial_balance,
                risk_amount=risk_amount, risk_type=risk_type,
                symbol=symbol, live_trading=live_trading,
                max_pending_bars=max_pending_bars,
                market_entry=is_market_entry_strategy(strategy_name),
                trend_filter=trend_filter,
                trailing_sl=trailing_sl,
                allow_tight_sl=allow_tight_sl,
                spread_points=spread_points,
                consolidation_filter=consolidation_filter,
                htf_bias=htf_bias,
            )

            if not backtest_results_df.empty:
                detailed_filename = f"detailed_results_{symbol}_{timeframe_name}.csv"
                backtest_results_df.to_csv(os.path.join(BACKTEST_SUMMARY_DIR, detailed_filename), index=False)
                # Also save standard filename for backward compatibility with GUI single-symbol view
                backtest_results_df.to_csv(os.path.join(BACKTEST_SUMMARY_DIR, f"detailed_results_{symbol}.csv"), index=False)
                
                final_balance = backtest_results_df.iloc[-1]["Balance"]
                win_rate = (wins / (wins + losses)) * 100 if (wins + losses) > 0 else 0
                total_trades = wins + losses + neither
                summary_results.append({
                    "Symbol": symbol, "Timeframe": timeframe_name, "Strategy": strategy_name,
                    "Total Trades": total_trades, "Wins": wins, "Losses": losses, "Neither": neither,
                    "Final Balance": round(final_balance, 2), "Win Rate (%)": round(win_rate, 2),
                })
            else:
                summary_results.append({
                    "Symbol": symbol, "Timeframe": timeframe_name, "Strategy": strategy_name,
                    "Total Trades": 0, "Wins": 0, "Losses": 0, "Neither": 0,
                    "Final Balance": round(initial_balance, 2), "Win Rate (%)": 0.0,
                })

    return summary_results


def main(live_trading=False, stop_event=None, config=None):
    os.makedirs(HISTORY_DATA_DIR, exist_ok=True)
    os.makedirs(BACKTEST_SUMMARY_DIR, exist_ok=True)

    mt5_ok = False
    if live_trading:
        mt5_ok = initialize_mt5(silent=False)
        if not mt5_ok:
            print("[ERROR] Cannot run live trading: MetaTrader 5 initialization failed.")
            return
    else:
        # In backtest mode, MT5 acts as a fallback if local CSV is missing
        mt5_ok = initialize_mt5(silent=True)

    if config is None:
        config = {}

    symbols_list = config.get("symbols", trading_pairs.symbols)
    if isinstance(symbols_list, str):
        symbols_list = [s.strip() for s in symbols_list.split(",") if s.strip()]

    try:
        if live_trading:
            while stop_event is None or not stop_event.is_set():
                for symbol in symbols_list:
                    if stop_event is not None and stop_event.is_set():
                        break
                    analyze_symbol(symbol, live_trading=True, config=config)
                # Sleep in 1-second ticks to respond to stop_event immediately
                for _ in range(60):
                    if stop_event is not None and stop_event.is_set():
                        break
                    time.sleep(1)
        else:
            all_summary = []
            for symbol in symbols_list:
                res = analyze_symbol(symbol, live_trading=False, config=config)
                if res:
                    all_summary.extend(res)
            if all_summary:
                summary_df = pd.DataFrame(all_summary)
                summary_filename = "backtest_summary.csv"
                summary_df.to_csv(os.path.join(BACKTEST_SUMMARY_DIR, summary_filename), index=False)
                print("\n=== CONSOLIDATED BACKTEST SUMMARY ===")
                print(summary_df.to_string(index=False))
    finally:
        if mt5_ok:
            shutdown_mt5()


if __name__ == "__main__":
    main(live_trading=False)
