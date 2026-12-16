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
from .settings import load_settings, HISTORY_DATA_DIR, BACKTEST_SUMMARY_DIR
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


def get_historical_data(symbol, timeframe, timeframe_name, start, end, prefer_local=True):
    filename = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{timeframe_name}.csv")

    # 1. Primary: Use local CSV if available and valid
    if prefer_local and os.path.exists(filename) and os.path.getsize(filename) > 64:
        try:
            df_check = pd.read_csv(filename, nrows=5)
            if not df_check.empty and any(c.lower() == "time" for c in df_check.columns):
                print(f"[INFO] Using local CSV for {symbol} ({timeframe_name}).")
                return True
        except Exception as e:
            print(f"[WARN] Local CSV for {symbol} ({timeframe_name}) is invalid ({e}). Falling back to MT5.")

    # 2. Fallback: Fetch from MetaTrader 5
    print(f"[INFO] Local CSV not available for {symbol} ({timeframe_name}). Falling back to MetaTrader 5...")
    if not initialize_mt5(silent=False):
        # Last resort check if an existing CSV file exists
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            print(f"[INFO] Using existing local CSV as last resort for {symbol} ({timeframe_name}).")
            return True
        print(f"No data retrieved for {symbol}, error code = {mt5.last_error() if hasattr(mt5, 'last_error') else 'N/A'}")
        return False

    rates = None
    try:
        rates = mt5.copy_rates_range(symbol, timeframe, start, end)
        if (rates is None or len(rates) == 0) and hasattr(mt5, "copy_rates_from_pos"):
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 50000)
    except Exception as e:
        print(f"[WARN] MT5 copy_rates failed: {e}")

    if rates is None or len(rates) == 0:
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            print(f"[INFO] MT5 copy_rates returned no data. Falling back to existing local CSV for {symbol}.")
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
        "tick_volume": "Volume",
        "real_volume": "Volume"
    }
    df.rename(columns=rename_map, inplace=True)
    
    df.to_csv(filename, index=False)
    print(f"[SUCCESS] Downloaded {len(df)} candles from MT5 and saved to {filename}.")
    return True


def prep_data(symbol, timeframe_name, visualize=False):
    filename = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{timeframe_name}.csv")
    df = pd.read_csv(filename)
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    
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
    model_symbol = f"{symbol}_{timeframe}" if timeframe else symbol
    sym_cfg = settings.get(model_symbol, settings.get(symbol, {}))
    polyorder     = sym_cfg.get("polyorder",     6)
    window_length = sym_cfg.get("window_length", 7)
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
    model_symbol = f"{symbol}_{timeframe}" if timeframe else symbol
    sym_cfg = settings.get(model_symbol, settings.get(symbol, {}))
    order = sym_cfg.get("order", 5)
    window_length = sym_cfg.get("window_length", 7)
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
    for src, col, price_col in ((highs, "Is_High", "High"), (lows, "Is_Low", "Low")):
        for i in src:
            j = i + lag
            if j < n:
                df.loc[df.index[j], col] = df[price_col].iloc[i]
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


def run_strategy(df, plot_df, RR, initial_balance, risk_amount, risk_type, symbol, live_trading=False, max_pending_bars=96):
    # Try querying account info. If MT5 is offline/uninitialized, fall back to initial_balance
    balance = initial_balance
    if live_trading:
        try:
            balance = mt5.account_info().balance
        except Exception:
            pass

    wins, losses, neither = 0, 0, 0
    results = []
    balance_history = []

    desired_pending_patterns = []

    high_arr = df["High"].to_numpy()
    low_arr = df["Low"].to_numpy()
    
    point_size = 0.01
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is not None:
            point_size = symbol_info.point
        elif live_trading:
            raise RuntimeError(f"[ERROR] Symbol info for {symbol} could not be retrieved from MetaTrader 5. The bot must be fully online.")
    except Exception as e:
        if live_trading:
            raise e
        point_size = 0.01
        
    raw_spreads = df["spread"].to_numpy() if "spread" in df.columns else np.zeros_like(low_arr)
    spread_arr = raw_spreads * point_size
    index_arr = df.index
 
    min_stop_dist = get_symbol_min_stop_distance(symbol)

    for trade in plot_df.itertuples():
        entry_price = float(trade.Entry)
        stop_loss = float(trade.Stop_Loss)
        take_profit = float(trade.Take_Profit)
        occurrence_time = trade.Occurence

        # Validate stop loss distance to prevent 'invalid stop loss' broker rejections
        sl_dist = abs(entry_price - stop_loss)
        if sl_dist < min_stop_dist:
            print(f"[INFO] Skipping trade for {symbol} at {occurrence_time}: stop loss too close to entry ({sl_dist:.5f} < min {min_stop_dist:.5f})")
            continue

        try:
            occ_loc = index_arr.get_loc(occurrence_time)
        except KeyError:
            neither += 1
            continue

        # Vectorized: search for entry, SL, TP after occurrence
        future_high = high_arr[occ_loc + 1:]
        future_low = low_arr[occ_loc + 1:]
        future_spread = spread_arr[occ_loc + 1:]
        future_index = index_arr[occ_loc + 1:]

        is_buy = stop_loss < entry_price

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
        sl_pos = sl_mask.argmax() if sl_mask.any() else len(post_high)
        tp_pos = tp_mask.argmax() if tp_mask.any() else len(post_low)

        if sl_mask.any() and sl_pos <= tp_pos:
            balance -= risk_amount
            result = "SL"
            losses += 1
        elif tp_mask.any():
            # Pay the trade's ACTUAL reward:risk (TP distance / SL distance),
            # not the fixed RR parameter -- strategies that target liquidity
            # pools have variable RR, and paying fixed RR inflates results.
            actual_rr = abs(take_profit - entry_price) / max(abs(entry_price - stop_loss), 1e-12)
            balance += risk_amount * actual_rr
            result = "TP"
            wins += 1
        else:
            result = "Pending"
            neither += 1

        results.append({
            "Occurrence": occurrence_time, "Entry": entry_price,
            "Stop_Loss": stop_loss, "Take_Profit": take_profit,
            "Result": result, "Balance": balance,
        })
        balance_history.append({"Occurrence": occurrence_time, "Balance": balance})

    if live_trading:
        _reconcile_pending_orders(symbol, desired_pending_patterns, risk_amount, risk_type, balance)

    return pd.DataFrame(results), wins, losses, neither


def _place_pending_order(symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance):
    try:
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
            "type": mt5.ORDER_TYPE_BUY_LIMIT if stop_loss < entry_price else mt5.ORDER_TYPE_SELL_LIMIT,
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


def _reconcile_pending_orders(symbol, desired_pending_patterns, risk_amount, risk_type, balance):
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
            _place_pending_order(symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance)
            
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
                _place_pending_order(symbol, entry_price, stop_loss, take_profit, risk_amount, risk_type, balance)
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
            df = prep_data(symbol, timeframe_name)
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

            backtest_results_df, wins, losses, neither = run_strategy(
                df, plot_df, RR=rr, initial_balance=initial_balance,
                risk_amount=risk_amount, risk_type=risk_type,
                symbol=symbol, live_trading=live_trading,
                max_pending_bars=max_pending_bars,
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
