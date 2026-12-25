"""
Echelnet Deriv Market & Backtesting Terminal Server
===================================================
Provides high-performance static file serving, JSON API endpoints, and
an interactive backtest execution engine matching the desktop GUI:
- POST /api/run-backtest: Starts backtest engine in a background thread
- POST /api/stop-backtest: Halts running backtest
- GET /api/backtest-logs: Streams real-time execution logs
- GET /api/backtests: Available backtest runs
- GET /api/backtest-detail: Full trade ledger, equity curve, metrics, and candles
- GET /api/batch-summary: Consolidated leaderboard
- GET/POST /api/strategies: List / create / update custom strategies (Strategy Lab)
- POST /api/strategies/test: Dry-run a strategy over local history (quick stats)
- POST /api/optimize: Bayesian parameter optimizer in a background thread
- GET /api/optimize-logs: Streams optimizer progress
- GET /api/opt-history: Optimization history records
- GET/POST /api/settings: Read / write currency/settings.json (strategy params)
"""

import http.server
import socketserver
import urllib.parse
import webbrowser
import json
import os
import sys
import glob
import threading
import io
import time
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
import numpy as np

PORT = 5000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_DIR = os.path.join(BASE_DIR, "history_data")
SUMMARY_DIR = os.path.join(BASE_DIR, "backtest_summary")
SET_FILES_DIR = os.path.join(BASE_DIR, "set_files")

# Global Backtest Execution State
active_backtest_thread = None
active_stop_event = threading.Event()
backtest_logs = []
backtest_status = "idle"  # "idle", "running", "finished", "error"
backtest_result_info = {}
backtest_run_id = 0
log_lock = threading.Lock()

# Global Optimizer Execution State (Strategy Lab)
opt_thread = None
opt_stop_event = threading.Event()
opt_logs = []
opt_status = "idle"  # "idle", "running", "finished", "error"
opt_result_info = {}

SETTINGS_PATH = os.path.join(BASE_DIR, "currency", "settings.json")


class LogCapture(io.TextIOBase):
    def __init__(self, target=None):
        self._target = target if target is not None else backtest_logs

    def write(self, s):
        if s:
            with log_lock:
                for line in s.splitlines():
                    if line.strip():
                        self._target.append(line)
        return len(s)

    def flush(self):
        pass


def run_backtest_worker(live_trading, config, run_id=None):
    global backtest_status, backtest_result_info, _backtests_cache
    from currency.unified_trading import main as run_trading_logic

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    capture = LogCapture(backtest_logs)
    sys.stdout = capture
    sys.stderr = capture

    try:
        with log_lock:
            if run_id is not None and run_id != backtest_run_id:
                return
            backtest_status = "running"
            backtest_logs.append(f"[INFO] Initializing system in {'Live Trading' if live_trading else 'Backtest'} mode...")
            backtest_logs.append(f"[INFO] Strategy: {config.get('strategy')}, Timeframe: {config.get('timeframe')}, Symbols: {config.get('symbols')}")

        run_trading_logic(live_trading, active_stop_event, config)

        sym = config.get("symbols", ["Volatility 100 Index"])
        if isinstance(sym, list):
            sym = sym[0]
        elif isinstance(sym, str):
            sym = sym.split(",")[0].strip()

        tf = config.get("timeframe", "M5")
        if tf == "All Timeframes" or "," in tf:
            tf = "M5"

        cand_filename = f"detailed_results_{sym}_{tf}.csv"
        if not os.path.exists(os.path.join(SUMMARY_DIR, cand_filename)):
            cand_filename = f"detailed_results_{sym}.csv"

        result_payload = {
            "symbol": sym,
            "timeframe": tf,
            "file": cand_filename,
            "runId": run_id,
        }
        with log_lock:
            if run_id is not None and run_id != backtest_run_id:
                return
            _backtests_cache = None
            backtest_result_info = result_payload
            backtest_logs.append("[INFO] Backtest execution completed successfully.")
            backtest_status = "finished"
    except Exception as e:
        with log_lock:
            if run_id is not None and run_id != backtest_run_id:
                return
            backtest_logs.append(f"[ERROR] Engine error: {str(e)}")
            backtest_status = "error"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def parse_symbol_and_tf(filename: str):
    base = filename.replace("detailed_results_", "").replace(".csv", "")
    parts = base.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in ["M1", "M5", "M10", "M15", "M30", "H1", "H4", "D1"]:
        return parts[0], parts[1]
    return base, "M5"


_candle_count_cache = {}


def count_history_candles(symbol: str, tf: str) -> int:
    """Rows in the local candle CSV for a symbol/timeframe (0 if missing).

    Cached by file mtime so repeated /api/backtests calls don't re-read
    multi-megabyte CSVs while the bot is actively downloading history.
    """
    for cand in (f"{symbol}_data_{tf}.csv", f"{symbol.replace(' Index', '')}_data_{tf}.csv"):
        path = os.path.join(HISTORY_DIR, cand)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        cached = _candle_count_cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                count = max(sum(1 for _ in f) - 1, 0)
        except OSError:
            continue
        _candle_count_cache[path] = (mtime, count)
        return count
    return 0


_backtests_cache = None  # (dir_signature, payload)


def get_available_backtests():
    """Available backtest runs, cached until the summary dir changes.

    Parsing 69 result CSVs with pandas takes seconds; the UI polls this
    endpoint on every backtest finish, so cache by (file, mtime) signature.
    """
    global _backtests_cache
    try:
        signature = tuple(
            (os.path.basename(f), st.st_mtime_ns, st.st_size)
            for f in sorted(glob.glob(os.path.join(SUMMARY_DIR, "detailed_results_*.csv")))
            for st in (os.stat(f),)
        )
    except OSError:
        signature = None
    if _backtests_cache and _backtests_cache[0] == signature:
        return _backtests_cache[1]

    pattern = os.path.join(SUMMARY_DIR, "detailed_results_*.csv")
    files = sorted(glob.glob(pattern))
    results = []

    for filepath in sorted(files):
        filename = os.path.basename(filepath)
        symbol, tf = parse_symbol_and_tf(filename)
        try:
            df = pd.read_csv(filepath)
            if df.empty:
                continue

            init_bal = 1000.0
            if "Initial_Balance" in df.columns:
                try:
                    cand_init = float(pd.to_numeric(df["Initial_Balance"], errors="coerce").dropna().iloc[0])
                    if np.isfinite(cand_init) and cand_init > 0:
                        init_bal = cand_init
                except Exception:
                    pass
            bal_series = pd.to_numeric(df["Balance"], errors="coerce").ffill().fillna(init_bal)
            pnl_series = bal_series.diff().fillna(bal_series.iloc[0] - init_bal)
            res_series = df["Result"].astype(str)
            win_mask = (res_series == "TP") | ((res_series == "TSL") & (pnl_series > 1e-6))
            loss_mask = (res_series == "SL") | ((res_series == "TSL") & (pnl_series < -1e-6))
            wins = int(win_mask.sum())
            losses = int(loss_mask.sum())
            pending = int((res_series == "Pending").sum())
            total = len(df)
            denom = wins + losses
            win_rate = (wins / denom * 100.0) if denom > 0 else 0.0

            final_bal = float(bal_series.iloc[-1])
            profit = final_bal - init_bal

            results.append({
                "file": filename,
                "symbol": symbol,
                "timeframe": tf,
                "totalTrades": total,
                "wins": wins,
                "losses": losses,
                "pending": pending,
                "winRate": round(win_rate, 2),
                "finalBalance": round(final_bal, 2),
                "netProfit": round(profit, 2),
                "candles": count_history_candles(symbol, tf),
            })
        except Exception:
            continue

    _backtests_cache = (signature, results)
    return results


def get_backtest_detail(filename: str):
    summary_root = os.path.realpath(SUMMARY_DIR)
    safe_name = os.path.basename(str(filename or ""))
    if not safe_name or not safe_name.endswith(".csv"):
        return {"error": "Invalid file parameter"}
    filepath = os.path.realpath(os.path.join(SUMMARY_DIR, safe_name))
    if not filepath.startswith(summary_root + os.sep) or not os.path.exists(filepath):
        return {"error": "File not found"}
    filename = safe_name

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return {"error": str(e)}

    symbol, tf = parse_symbol_and_tf(filename)

    init_bal = 1000.0
    if not df.empty and "Initial_Balance" in df.columns:
        try:
            cand_init = float(pd.to_numeric(df["Initial_Balance"], errors="coerce").dropna().iloc[0])
            if np.isfinite(cand_init) and cand_init > 0:
                init_bal = cand_init
        except Exception:
            pass
    risk_type = "fixed"
    if not df.empty and "Risk_Type" in df.columns:
        rt_vals = df["Risk_Type"].dropna().astype(str)
        if not rt_vals.empty:
            rt_raw = rt_vals.iloc[0].strip().lower()
            risk_type = "percentage" if rt_raw in ("percentage", "percent", "pct", "%") else "fixed"
    risk_amount_meta = None
    if not df.empty and "Risk_Amount" in df.columns:
        try:
            ra_vals = pd.to_numeric(df["Risk_Amount"], errors="coerce").dropna()
            if not ra_vals.empty and np.isfinite(float(ra_vals.iloc[0])):
                risk_amount_meta = float(ra_vals.iloc[0])
        except Exception:
            pass

    trades = []
    equity_curve = []
    prev_balance = init_bal
    peak_balance = init_bal
    max_dd_dollars = 0.0
    max_dd_pct = 0.0
    gross_profit = 0.0
    gross_loss = 0.0

    equity_curve.append({
        "time": str(df["Occurrence"].iloc[0]) if not df.empty else "Start",
        "balance": round(init_bal, 2),
        "drawdown": 0.0,
        "drawdownPct": 0.0
    })

    for idx, row in df.iterrows():
        entry = float(row.get("Entry", 0.0))
        sl = float(row.get("Stop_Loss", 0.0))
        tp = float(row.get("Take_Profit", 0.0))
        res = str(row.get("Result", "Pending"))
        bal = float(row.get("Balance", prev_balance))
        t_str = str(row.get("Occurrence", ""))

        trade_type = "BUY" if sl < entry else "SELL"
        pnl = bal - prev_balance

        if pnl > 0:
            gross_profit += pnl
        elif pnl < 0:
            gross_loss += abs(pnl)

        if bal > peak_balance:
            peak_balance = bal

        dd = peak_balance - bal
        dd_pct = (dd / peak_balance * 100.0) if peak_balance > 0 else 0.0
        if dd > max_dd_dollars:
            max_dd_dollars = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        prev_balance = bal

        trade_item = {
            "id": idx + 1,
            "time": t_str,
            "type": trade_type,
            "entry": round(entry, 5),
            "sl": round(sl, 5),
            "tp": round(tp, 5),
            "result": res,
            "pnl": round(pnl, 2),
            "balance": round(bal, 2)
        }
        if "Risk_Dollars" in df.columns:
            try:
                rd = float(row.get("Risk_Dollars"))
                if np.isfinite(rd):
                    trade_item["riskDollars"] = round(rd, 4)
            except Exception:
                pass
        if "Pnl_R" in df.columns:
            try:
                pr = float(row.get("Pnl_R"))
                if np.isfinite(pr):
                    trade_item["pnlR"] = round(pr, 6)
            except Exception:
                pass
        trades.append(trade_item)

        equity_curve.append({
            "time": t_str,
            "balance": round(bal, 2),
            "drawdown": round(dd, 2),
            "drawdownPct": round(dd_pct, 2)
        })

    wins = len([t for t in trades if t["result"] == "TP" or (t["result"] == "TSL" and t["pnl"] > 1e-6)])
    tsl_wins = len([t for t in trades if t["result"] == "TSL" and t["pnl"] > 1e-6])
    losses = len([t for t in trades if t["result"] == "SL" or (t["result"] == "TSL" and t["pnl"] < -1e-6)])
    pending = len([t for t in trades if t["result"] == "Pending"])
    denom = wins + losses
    win_rate = (wins / denom * 100.0) if denom > 0 else 0.0
    final_bal = trades[-1]["balance"] if trades else init_bal
    net_profit = final_bal - init_bal
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    candles = []
    candle_candidates = [
        f"{symbol}_data_{tf}.csv",
        f"{symbol.replace(' Index', '')}_data_{tf}.csv",
        f"{symbol}_data_M5.csv",
        f"{symbol}_data_M10.csv",
        f"{symbol}_data_M15.csv",
        f"{symbol}_data_M1.csv",
    ]
    for cand_name in candle_candidates:
        cand_path = os.path.join(HISTORY_DIR, cand_name)
        if os.path.exists(cand_path):
            try:
                cdf = pd.read_csv(cand_path)
                candles = cdf[["time", "Open", "High", "Low", "Close", "Volume"]].to_dict(orient="records")
                if len(candles) > 0:
                    break
            except Exception:
                continue

    # Pre-calculate trade lifecycles (Signal -> Entry -> Exit) and Swing Points
    if candles and trades:
        import calendar, bisect
        c_times = [str(c["time"]) for c in candles]
        c_highs = [float(c.get("High", c.get("high", 0))) for c in candles]
        c_lows = [float(c.get("Low", c.get("low", 0))) for c in candles]
        c_len = len(candles)

        # Detect swing points on candles
        try:
            from currency.unified_trading import clean_data, detect_pivot_points
            clean_data(cdf, symbol, timeframe=tf)
            detect_pivot_points(cdf, symbol, timeframe=tf)
        except Exception:
            pass

        def parse_str_to_epoch(s):
            try:
                parts = s.replace("T", " ").replace("Z", "").split(".")[0]
                dt = datetime.strptime(parts, "%Y-%m-%d %H:%M:%S")
                return calendar.timegm(dt.utctimetuple())
            except Exception:
                return 0

        c_epochs = [parse_str_to_epoch(t) for t in c_times]
        time_to_c_idx = {t: i for i, t in enumerate(c_times)}

        # Strategy-aware pivot point count (Noir: 6, BreakerBlock/Tops: 5, Structure2: 3)
        detected_strategy = "Structure2"
        summary_path = os.path.join(SUMMARY_DIR, "backtest_summary.csv")
        if os.path.exists(summary_path):
            try:
                s_df = pd.read_csv(summary_path)
                match_s = s_df[(s_df["Symbol"] == symbol) & (s_df["Timeframe"] == tf)]
                if not match_s.empty and "Strategy" in match_s.columns:
                    detected_strategy = str(match_s["Strategy"].iloc[0])
            except Exception:
                pass

        from currency.modules.strategy_registry import (
            STRATEGY_PIVOT_COUNTS as strategy_pivot_map,
            MARKET_ENTRY_STRATEGIES,
        )
        is_market_strategy = detected_strategy in MARKET_ENTRY_STRATEGIES
        default_sw_count = strategy_pivot_map.get(detected_strategy, 3)

        # Precompute exact CHoCH pullback-retest role annotations (Strong High/Low, Crossed HL/LH, Pullback)
        choch_signal_map = {}
        fractal_swings = []
        fractal_wing = 2
        if detected_strategy in ("ChochPullbackRetest", "ChochScalper"):
            try:
                from currency.modules.choch_pullback_retest import find_signals as _choch_find_signals
                from currency.modules.choch_scalper import DEFAULTS as _choch_scalper_defaults
                cdf_idx = cdf.copy()
                cdf_idx["time"] = pd.to_datetime(cdf_idx["time"])
                cdf_idx.set_index("time", inplace=True)
                cdf_idx.sort_index(inplace=True)
                sigs = (
                    _choch_find_signals(cdf_idx, **_choch_scalper_defaults)
                    if detected_strategy == "ChochScalper"
                    else _choch_find_signals(cdf_idx)
                )
                for _, sr in sigs.iterrows():
                    key = str(pd.Timestamp(sr["EntryTime"]))
                    is_sell = str(sr["Direction"]).upper() == "SELL"
                    roles = []
                    if pd.notna(sr.get("EqhPos")):
                        eqp = int(sr["EqhPos"])
                        if 0 <= eqp < c_len:
                            roles.append({
                                "time": c_times[eqp],
                                "type": "High" if is_sell else "Low",
                                "role": "EQH" if is_sell else "EQL",
                                "price": round(float(sr["EqhLevel"]), 5)
                            })
                    if pd.notna(sr.get("StrongPos")):
                        sp = int(sr["StrongPos"])
                        if 0 <= sp < c_len:
                            roles.append({
                                "time": c_times[sp],
                                "type": "High" if is_sell else "Low",
                                "role": "Strong High" if is_sell else "Strong Low",
                                "price": round(float(sr["StrongExtreme"]), 5)
                            })
                    if pd.notna(sr.get("CrossedPos")):
                        cp = int(sr["CrossedPos"])
                        if 0 <= cp < c_len:
                            roles.append({
                                "time": c_times[cp],
                                "type": "Low" if is_sell else "High",
                                "role": "Crossed HL" if is_sell else "Crossed LH",
                                "price": round(float(sr["CrossedLevel"]), 5)
                            })
                    if pd.notna(sr.get("ChochPos")):
                        chp = int(sr["ChochPos"])
                        if 0 <= chp < c_len:
                            roles.append({
                                "time": c_times[chp],
                                "type": "Low" if is_sell else "High",
                                "role": "CHoCH down" if is_sell else "CHoCH up",
                                "price": round(float(cdf["Close"].iloc[chp]), 5)
                            })
                    if pd.notna(sr.get("PullbackPos")):
                        pp = int(sr["PullbackPos"])
                        if 0 <= pp < c_len:
                            roles.append({
                                "time": c_times[pp],
                                "type": "High" if is_sell else "Low",
                                "role": "Pullback LH" if is_sell else "Pullback HL",
                                "price": round(float(sr["PullbackExtreme"]), 5)
                            })
                    roles.sort(key=lambda r: r["time"])
                    if roles:
                        choch_signal_map[key] = roles
            except Exception:
                choch_signal_map = {}
            try:
                from currency.modules.limit_confirmation import _swings
                fractal_swings = _swings(cdf, wing=fractal_wing)
            except Exception:
                fractal_swings = []

        for t in trades:
            t_time_str = t["time"]
            t_epoch = parse_str_to_epoch(t_time_str)
            sig_idx = time_to_c_idx.get(t_time_str, -1)

            if sig_idx == -1 and t_epoch > 0:
                pos = bisect.bisect_left(c_epochs, t_epoch)
                best_idx = -1
                min_diff = 3600 * 24
                for cand_pos in (pos - 1, pos, pos + 1):
                    if 0 <= cand_pos < c_len:
                        diff = abs(c_epochs[cand_pos] - t_epoch)
                        if diff < min_diff:
                            min_diff = diff
                            best_idx = cand_pos
                if min_diff <= 1800:
                    sig_idx = best_idx

            t["sig_idx"] = sig_idx
            t["sig_time"] = t_time_str
            t["entry_idx"] = -1
            t["entry_time"] = None
            t["exit_idx"] = -1
            t["exit_time"] = None
            t["exit_reason"] = t["result"]
            t["exit_price"] = t["tp"] if t["result"] == "TP" else (t["sl"] if t["result"] == "SL" else None)
            t["order_type"] = "MARKET" if is_market_strategy else "LIMIT"
            t["swing_points"] = []

            if sig_idx != -1:
                # Key swing points that caused this trade (plotted at the REAL pivot bar timestamp)
                if detected_strategy in ("ChochPullbackRetest", "ChochScalper") and t_time_str in choch_signal_map:
                    t["swing_points"] = choch_signal_map[t_time_str]
                elif detected_strategy in ("ChochPullbackRetest", "ChochScalper") and fractal_swings:
                    # Fallback: only swings confirmed on or before sig_idx; display at actual pivot bar (confirm_pos - wing)
                    known_swings = [s for s in fractal_swings if max(0, sig_idx - 120) <= s[0] <= sig_idx]
                    key_swings = known_swings[-default_sw_count:] if len(known_swings) >= default_sw_count else known_swings
                    for confirm_pos, price_val, kind in key_swings:
                        pivot_pos = max(0, confirm_pos - fractal_wing)
                        t["swing_points"].append({
                            "time": c_times[pivot_pos],
                            "type": "High" if kind == "H" else "Low",
                            "price": round(float(price_val), 5)
                        })
                elif "Is_High" in cdf.columns:
                    start_search = max(0, sig_idx - 120)
                    sub_cdf = cdf.iloc[start_search:sig_idx + 1]
                    pivots_sub = sub_cdf[sub_cdf["Is_High"].notna() | sub_cdf["Is_Low"].notna()]

                    sw_count = default_sw_count
                    if len(pivots_sub) >= 6:
                        # Detect Noir: 6th pivot back is High equal to entry price
                        p6 = pivots_sub.iloc[-6]
                        if pd.notna(p6["Is_High"]) and abs(float(p6["Is_High"]) - t["entry"]) < 0.1:
                            sw_count = 6

                    key_swings = pivots_sub.iloc[-sw_count:] if len(pivots_sub) >= sw_count else pivots_sub

                    for _, r in key_swings.iterrows():
                        is_h = pd.notna(r["Is_High"])
                        val = float(r["Is_High"] if is_h else r["Is_Low"])
                        t_col = "Is_High_Time" if is_h else "Is_Low_Time"
                        pivot_time = str(r[t_col]) if (t_col in r and pd.notna(r[t_col])) else str(r["time"])
                        t["swing_points"].append({
                            "time": pivot_time,
                            "type": "High" if is_h else "Low",
                            "price": round(val, 5)
                        })

                is_buy = t["sl"] < t["entry"]
                entry_price = t["entry"]
                sl_price = t["sl"]
                tp_price = t["tp"]

                if is_market_strategy:
                    t["entry_idx"] = sig_idx
                    t["entry_time"] = c_times[sig_idx]
                else:
                    for i in range(sig_idx + 1, min(c_len, sig_idx + 500)):
                        lo = c_lows[i]
                        hi = c_highs[i]
                        if (is_buy and lo <= entry_price) or (not is_buy and hi >= entry_price):
                            t["entry_idx"] = i
                            t["entry_time"] = c_times[i]
                            break

                if t["entry_idx"] != -1:
                    for j in range(t["entry_idx"], min(c_len, t["entry_idx"] + 1000)):
                        lo = c_lows[j]
                        hi = c_highs[j]
                        if is_buy:
                            hit_sl = lo <= sl_price
                            hit_tp = hi >= tp_price
                        else:
                            hit_sl = hi >= sl_price
                            hit_tp = lo <= tp_price

                        if (hit_sl and t["result"] == "SL") or (hit_tp and t["result"] == "TP") or hit_sl or hit_tp:
                            t["exit_idx"] = j
                            t["exit_time"] = c_times[j]
                            break

    all_pivots = []
    if candles and "cdf" in locals():
        try:
            if detected_strategy in ("ChochPullbackRetest", "ChochScalper") and fractal_swings:
                for confirm_pos, price_val, kind in fractal_swings:
                    pivot_pos = max(0, confirm_pos - fractal_wing)
                    all_pivots.append({
                        "time": c_times[pivot_pos],
                        "type": "High" if kind == "H" else "Low",
                        "price": round(float(price_val), 5),
                    })
            elif "Is_High" in cdf.columns:
                piv_df = cdf[cdf["Is_High"].notna() | cdf["Is_Low"].notna()]
                for _, r in piv_df.iterrows():
                    if pd.notna(r["Is_High"]):
                        pt = str(r["Is_High_Time"]) if ("Is_High_Time" in r and pd.notna(r["Is_High_Time"])) else str(r["time"])
                        all_pivots.append({
                            "time": pt,
                            "type": "High",
                            "price": round(float(r["Is_High"]), 5),
                        })
                    if pd.notna(r["Is_Low"]):
                        pt = str(r["Is_Low_Time"]) if ("Is_Low_Time" in r and pd.notna(r["Is_Low_Time"])) else str(r["time"])
                        all_pivots.append({
                            "time": pt,
                            "type": "Low",
                            "price": round(float(r["Is_Low"]), 5),
                        })
            all_pivots.sort(key=lambda p: p["time"])
        except Exception:
            all_pivots = []

    return {
        "symbol": symbol,
        "timeframe": tf,
        "filename": filename,
        "pivots": all_pivots,
        "metrics": {
            "initialBalance": round(init_bal, 2),
            "finalBalance": round(final_bal, 2),
            "netProfit": round(net_profit, 2),
            "netProfitPct": round((net_profit / init_bal) * 100.0, 2) if init_bal > 0 else 0.0,
            "riskType": risk_type,
            "riskAmount": risk_amount_meta,
            "totalTrades": len(trades),
            "wins": wins,
            "losses": losses,
            "pending": pending,
            "winRate": round(win_rate, 2),
            "profitFactor": round(profit_factor, 2),
            "maxDrawdown": round(max_dd_dollars, 2),
            "maxDrawdownPct": round(max_dd_pct, 2)
        },
        "trades": trades,
        "equityCurve": equity_curve,
        "candles": candles
    }


def get_batch_summary():
    path = os.path.join(SUMMARY_DIR, "structure2_batch_summary.csv")
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict(orient="records")
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Strategy Lab helpers
# ---------------------------------------------------------------------------

def _opt_log(msg):
    with log_lock:
        for line in str(msg).splitlines():
            if line.strip():
                opt_logs.append(line)


def run_optimize_worker(opts):
    global opt_status, opt_result_info
    from currency.modules.param_optimizer import optimize as run_optimize

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    capture = LogCapture(opt_logs)
    sys.stdout = capture
    sys.stderr = capture

    try:
        opt_status = "running"
        iterations = int(opts.get("iterations", 60))
        _opt_log(f"[INFO] Optimizer started for {opts.get('symbol')} {opts.get('timeframe')}")
        best, history = run_optimize(
            symbol=opts.get("symbol", "Volatility 100 Index"),
            timeframe=opts.get("timeframe", "M5"),
            start_str=opts.get("start_date") or None,
            end_str=opts.get("end_date") or None,
            n_iterations=iterations,
            n_initial=min(20, iterations),
            rr=float(opts.get("rr", 5.0)),
            risk_amount=float(opts.get("risk_amount", 25.0)),
            initial_balance=float(opts.get("initial_balance", 1000.0)),
            min_trades=int(opts.get("min_trades", 5)),
            strategies=opts.get("strategies") or None,
            progress_callback=_opt_log,
            stop_check=opt_stop_event.is_set,
            trend_filter=str(opts.get("trend_filter", "off") or "off"),
            optimize_trend=bool(opts.get("optimize_trend", False)),
            trend_wing_min=int(opts.get("trend_wing_min", 0)),
            trend_wing_max=int(opts.get("trend_wing_max", 20)),
            allow_tight_sl=opts.get("allow_tight_sl", "auto"),
            spread_points=opts.get("spread_points", None),
            consolidation_filter=str(opts.get("consolidation_filter", "off") or "off"),
            htf_bias=str(opts.get("htf_bias", "off") or "off"),
            optimize_htf=bool(opts.get("optimize_htf", False)),
            method=str(opts.get("method", "bayesian") or "bayesian"),
            pop_size=int(opts.get("pop_size", 40)),
            generations=int(opts.get("generations", 25)),
            mutation_rate=float(opts.get("mutation_rate", 0.18)),
            fitness=str(opts.get("fitness", "profit") or "profit"),
        )
        opt_result_info = {
            "best": best,
            "symbol": opts.get("symbol"),
            "timeframe": opts.get("timeframe"),
        }
        if best:
            _opt_log("[DONE] Optimization finished. Best params saved to settings.json.")
            opt_status = "finished"
        else:
            _opt_log("[WARN] Optimization produced no result.")
            opt_status = "error"
    except Exception as e:
        _opt_log(f"[ERROR] Optimizer error: {str(e)}")
        opt_status = "error"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def get_strategies_payload():
    from custom_strategies.engine import list_custom_strategies, builtin_metadata
    return {"builtin": builtin_metadata(), "custom": list_custom_strategies()}


def test_strategy(defn, symbol, tf, rr=2.0, params=None,
                  risk_amount=25.0, initial_balance=1000.0,
                  max_pending_bars=96):
    """Dry-run a custom strategy over local history and return quick stats."""
    from currency.modules.param_optimizer import _fetch_data, _clean_and_detect, _run_backtest
    from custom_strategies.engine import generate_signals

    settings = get_settings_raw()
    sym_cfg = settings.get(f"{symbol}_{tf}", settings.get(symbol, {})) if isinstance(settings, dict) else {}
    polyorder = int(sym_cfg.get("polyorder", 6))
    window_length = int(sym_cfg.get("window_length", 7))
    order = int(sym_cfg.get("order", 5))

    start = datetime.now() - timedelta(days=365)
    end = datetime.now()
    df = _fetch_data(symbol, tf, start, end)
    if df is None or len(df) < 100:
        return {"error": f"No local history data found for {symbol} {tf}. "
                         f"Run a backtest for it first to download data."}

    _clean_and_detect(df, polyorder, window_length, order)
    plot_df = generate_signals(defn, df, rr=rr, params=params)

    result = {
        "symbol": symbol,
        "timeframe": tf,
        "candles": int(len(df)),
        "signals": int(len(plot_df)),
        "long": 0,
        "short": 0,
        "wins": 0,
        "losses": 0,
        "neither": 0,
        "winRate": 0.0,
        "netProfit": 0.0,
        "finalBalance": initial_balance,
        "sample": [],
    }
    if plot_df.empty:
        result["error"] = "Strategy produced no signals on this dataset."
        return result

    is_buy = plot_df["Stop_Loss"] < plot_df["Entry"]
    result["long"] = int(is_buy.sum())
    result["short"] = int((~is_buy).sum())

    raw_spreads = df["spread"].to_numpy() if "spread" in df.columns else np.zeros(len(df))
    spread_arr = raw_spreads * 0.01
    wins, losses, neither, final_balance = _run_backtest(
        df, plot_df, rr, initial_balance, risk_amount,
        point_size=0.01, min_stop_dist=0.0, spread_arr=spread_arr,
        max_pending_bars=max_pending_bars,
    )
    total = wins + losses
    result.update({
        "wins": wins,
        "losses": losses,
        "neither": neither,
        "winRate": round(wins / total * 100.0, 2) if total else 0.0,
        "netProfit": round(final_balance - initial_balance, 2),
        "finalBalance": round(final_balance, 2),
    })

    head = plot_df[["Occurence", "Entry", "Stop_Loss", "Take_Profit"]].head(10).copy()
    head["Occurence"] = head["Occurence"].astype(str)
    for col in ["Entry", "Stop_Loss", "Take_Profit"]:
        head[col] = head[col].round(5)
    result["sample"] = head.to_dict(orient="records")
    return result


def get_settings_raw():
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_settings_raw(settings):
    if not isinstance(settings, dict):
        raise ValueError("Settings payload must be a JSON object")
    for k, v in settings.items():
        if not isinstance(v, dict):
            raise ValueError(f"Settings entry '{k}' must be an object")
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=4)
    return True


def _sanitize_set_filename(raw_name):
    import re
    base = os.path.basename(str(raw_name or "").strip())
    if base.lower().endswith(".set"):
        base = base[:-4]
    clean = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(" ._")
    if not clean:
        raise ValueError("Invalid .set file name")
    return f"{clean}.set"


def serialize_set_dict(data):
    """Serialize UI + strategy + pivot config to MT5-style key=value .set text."""
    lines = [
        "; Echelnet Trading Engine Preset (.set)",
        f"; Saved: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    ordered_keys = [
        "symbol", "timeframe", "start_date", "end_date", "strategy",
        "initial_balance", "risk_amount", "risk_type", "rr",
        "max_pending_bars", "direction", "trend_filter", "htf_bias", "trailing_sl",
        "consolidation_filter", "allow_tight_sl", "spread_points",
        "polyorder", "window_length", "order",
    ]
    for k in ordered_keys:
        v = data.get(k, "")
        if v is None:
            v = ""
        lines.append(f"{k}={v}")
    sp = data.get("strategy_params") or {}
    if isinstance(sp, dict):
        for pk, pv in sorted(sp.items()):
            lines.append(f"param.{pk}={pv}")
    return "\n".join(lines) + "\n"


def parse_set_text(text):
    """Parse MT5-style key=value .set text into a structured dict."""
    out = {"strategy_params": {}}
    num_float_keys = {"initial_balance", "risk_amount", "rr", "spread_points"}
    num_int_keys = {"max_pending_bars", "polyorder", "window_length", "order"}
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";") or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k.startswith("param."):
            pk = k[6:].strip()
            if pk:
                try:
                    out["strategy_params"][pk] = float(v)
                except ValueError:
                    out["strategy_params"][pk] = v
        elif k in num_int_keys:
            if v != "":
                try:
                    out[k] = int(round(float(v)))
                except ValueError:
                    pass
        elif k in num_float_keys:
            if v == "":
                out[k] = None
            else:
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
        else:
            out[k] = v
    return out


def apply_set_to_settings(data):
    """Persist pivot & strategy_params from a loaded .set file into currency/settings.json
    for ALL symbols listed in the preset (comma-separated portfolios included)."""
    syms = [s.strip() for s in str(data.get("symbol", "") or "").split(",") if s.strip()]
    tf = str(data.get("timeframe", "M5") or "M5").strip()
    strat = str(data.get("strategy", "") or "").strip()
    if not syms:
        return
    settings = get_settings_raw()
    if not isinstance(settings, dict):
        settings = {}
    targets = []
    for sym in syms:
        targets.append(sym)
        if tf and tf != "All Timeframes" and "," not in tf:
            targets.append(f"{sym}_{tf}")
    sp = data.get("strategy_params") or {}
    for tk in targets:
        if tk not in settings or not isinstance(settings[tk], dict):
            settings[tk] = {}
        for pkey in ("polyorder", "window_length", "order"):
            if pkey in data and data[pkey] is not None:
                settings[tk][pkey] = int(data[pkey])
        if strat:
            settings[tk]["best_strategy"] = strat
        if data.get("trend_filter"):
            settings[tk]["trend_filter"] = str(data["trend_filter"])
        if data.get("htf_bias"):
            settings[tk]["htf_bias"] = str(data["htf_bias"])
        if isinstance(sp, dict) and sp:
            settings[tk]["strategy_params"] = dict(sp)
            psp = settings[tk].get("per_strategy_params")
            if not isinstance(psp, dict):
                psp = {}
            if strat:
                psp[strat] = dict(sp)
            settings[tk]["per_strategy_params"] = psp
    save_settings_raw(settings)


def list_set_files():
    os.makedirs(SET_FILES_DIR, exist_ok=True)
    items = []
    for path in sorted(glob.glob(os.path.join(SET_FILES_DIR, "*.set"))):
        fname = os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                parsed = parse_set_text(f.read())
            items.append({
                "file": fname,
                "name": fname[:-4],
                "symbol": parsed.get("symbol", ""),
                "timeframe": parsed.get("timeframe", ""),
                "strategy": parsed.get("strategy", ""),
                "mtime": os.path.getmtime(path),
            })
        except OSError:
            continue
    return items


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        pass


class TerminalRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            params = urllib.parse.parse_qs(parsed.query)

            if path == "/api/backtests":
                self.send_json(get_available_backtests())
            elif path == "/api/backtest-detail":
                filename = params.get("file", [""])[0]
                if not filename:
                    self.send_json({"error": "Missing file parameter"}, status=400)
                else:
                    self.send_json(get_backtest_detail(filename))
            elif path == "/api/batch-summary":
                self.send_json(get_batch_summary())
            elif path == "/api/backtest-logs":
                since = int(params.get("since", [0])[0])
                with log_lock:
                    new_logs = backtest_logs[since:]
                    next_idx = len(backtest_logs)
                    cur_status = backtest_status
                    cur_result = dict(backtest_result_info) if isinstance(backtest_result_info, dict) else {}
                    cur_run_id = backtest_run_id
                self.send_json({
                    "status": cur_status,
                    "logs": new_logs,
                    "nextIndex": next_idx,
                    "result": cur_result,
                    "runId": cur_run_id
                })
            elif path == "/api/strategies":
                self.send_json(get_strategies_payload())
            elif path == "/api/strategies/chart-context":
                from custom_strategies.engine import chart_context, StrategyValidationError
                symbol = params.get("symbol", ["Volatility 100 Index"])[0]
                timeframe = params.get("timeframe", ["M5"])[0]
                settings = get_settings_raw()
                sym_cfg = (settings.get(f"{symbol}_{timeframe}") or settings.get(symbol) or {}) \
                    if isinstance(settings, dict) else {}
                try:
                    self.send_json(chart_context(symbol, timeframe, pivot_settings=sym_cfg))
                except StrategyValidationError as e:
                    self.send_json({"error": str(e)}, status=400)
                except Exception as e:
                    self.send_json({"error": f"Failed to build chart context: {e}"}, status=500)
            elif path == "/api/optimize-logs":
                since = int(params.get("since", [0])[0])
                with log_lock:
                    new_logs = opt_logs[since:]
                    next_idx = len(opt_logs)
                self.send_json({
                    "status": opt_status,
                    "logs": new_logs,
                    "nextIndex": next_idx,
                    "result": opt_result_info
                })
            elif path == "/api/opt-history":
                from currency.modules.param_optimizer import load_opt_history
                self.send_json(load_opt_history())
            elif path == "/api/settings":
                self.send_json(get_settings_raw())
            elif path == "/api/set-files":
                self.send_json(list_set_files())
            elif path == "/api/set-files/load":
                raw_name = params.get("file", [""])[0]
                try:
                    fname = _sanitize_set_filename(raw_name)
                    os.makedirs(SET_FILES_DIR, exist_ok=True)
                    root = os.path.realpath(SET_FILES_DIR)
                    target = os.path.realpath(os.path.join(SET_FILES_DIR, fname))
                    if not target.startswith(root + os.sep) or not os.path.exists(target):
                        self.send_json({"error": f"Set file '{fname}' not found"}, status=404)
                    else:
                        with open(target, "r", encoding="utf-8") as f:
                            text = f.read()
                        parsed = parse_set_text(text)
                        apply_set_to_settings(parsed)
                        self.send_json({"file": fname, "config": parsed, "text": text})
                except ValueError as e:
                    self.send_json({"error": str(e)}, status=400)
            else:
                super().do_GET()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            import traceback
            traceback.print_exc(file=sys.__stderr__)

    def do_POST(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            req_data = json.loads(body) if body else {}

            if path == "/api/run-backtest":
                global active_backtest_thread, active_stop_event, backtest_logs, backtest_status, backtest_result_info, backtest_run_id, _backtests_cache

                symbols_str = req_data.get("symbols", "Volatility 100 Index")
                symbols_list = [s.strip() for s in symbols_str.split(",") if s.strip()]

                tf = req_data.get("timeframe", "M5")
                strategy = req_data.get("strategy", "Structure2")
                initial_bal = float(req_data.get("initial_balance", 1000.0))
                risk_amt = float(req_data.get("risk_amount", 25.0))
                risk_type = req_data.get("risk_type", "fixed")
                rr = float(req_data.get("rr", 5.0))
                # Pending-entry expiry in candles; 0 = never expire.
                max_pending_bars = int(req_data.get("max_pending_bars", 96))
                direction = req_data.get("direction", "Both")
                trend_filter = str(req_data.get("trend_filter", "off") or "off")
                htf_bias = str(req_data.get("htf_bias", "off") or "off")
                trailing_sl = str(req_data.get("trailing_sl", "off") or "off")
                consolidation_filter = str(req_data.get("consolidation_filter", "off") or "off")
                allow_tight_sl = str(req_data.get("allow_tight_sl", "auto") or "auto")
                raw_sp = req_data.get("spread_points", None)
                spread_points = None
                if raw_sp not in (None, ""):
                    try:
                        spread_points = max(0.0, float(raw_sp))
                    except (TypeError, ValueError):
                        spread_points = None
                live_trading = req_data.get("mode", "backtest") == "live"

                start_date_str = req_data.get("start_date", "")
                end_date_str = req_data.get("end_date", "")
                start_dt = None
                end_dt = None
                if start_date_str:
                    try:
                        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
                    except Exception:
                        pass
                if end_date_str:
                    try:
                        end_dt = datetime.strptime(end_date_str, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
                    except Exception:
                        pass

                config = {
                    "symbols": symbols_list,
                    "timeframe": tf,
                    "strategy": strategy,
                    "initial_balance": initial_bal,
                    "risk_amount": risk_amt,
                    "risk_type": risk_type,
                    "rr": rr,
                    "max_pending_bars": max_pending_bars,
                    "direction": direction,
                    "trend_filter": trend_filter,
                    "htf_bias": htf_bias,
                    "trailing_sl": trailing_sl,
                    "consolidation_filter": consolidation_filter,
                    "allow_tight_sl": allow_tight_sl,
                    "spread_points": spread_points,
                    "start_time": start_dt,
                    "end_time": end_dt
                }

                active_stop_event.clear()
                with log_lock:
                    backtest_run_id += 1
                    this_run_id = backtest_run_id
                    backtest_logs.clear()
                    backtest_result_info = {}
                    backtest_status = "running"
                    _backtests_cache = None

                active_backtest_thread = threading.Thread(
                    target=run_backtest_worker,
                    args=(live_trading, config, this_run_id),
                    daemon=True
                )
                active_backtest_thread.start()

                self.send_json({"status": "started", "runId": this_run_id, "message": "Backtest engine launched."})

            elif path == "/api/stop-backtest":
                active_stop_event.set()
                with log_lock:
                    backtest_logs.append("[WARN] Force shutdown signal sent.")
                self.send_json({"status": "stopping"})

            elif path == "/api/strategies":
                from custom_strategies.engine import save_custom_strategy, StrategyValidationError
                try:
                    saved = save_custom_strategy(req_data)
                    self.send_json({"status": "saved", "strategy": saved})
                except StrategyValidationError as e:
                    self.send_json({"error": str(e)}, status=400)
                except Exception as e:
                    self.send_json({"error": f"Failed to save strategy: {e}"}, status=500)

            elif path == "/api/strategies/delete":
                from custom_strategies.engine import delete_custom_strategy, BUILTIN_STRATEGY_NAMES
                name = req_data.get("name", "")
                if name in BUILTIN_STRATEGY_NAMES:
                    self.send_json({"error": "Built-in strategies cannot be deleted"}, status=400)
                elif delete_custom_strategy(name):
                    self.send_json({"status": "deleted", "name": name})
                else:
                    self.send_json({"error": f"Strategy '{name}' not found"}, status=404)

            elif path == "/api/strategies/test":
                from custom_strategies.engine import (
                    validate_definition, get_custom_strategy, StrategyValidationError,
                )
                try:
                    symbol = req_data.get("symbol", "Volatility 100 Index")
                    tf = req_data.get("timeframe", "M5")
                    rr = float(req_data.get("rr", 2.0))
                    if "strategy" in req_data and isinstance(req_data["strategy"], dict):
                        defn = validate_definition(req_data["strategy"])
                    else:
                        name = req_data.get("name", "")
                        defn = get_custom_strategy(name)
                        if defn is None:
                            return self.send_json(
                                {"error": f"Custom strategy '{name}' not found"}, status=404)
                    result = test_strategy(
                        defn, symbol, tf, rr=rr,
                        params=req_data.get("params"),
                        risk_amount=float(req_data.get("risk_amount", 25.0)),
                        initial_balance=float(req_data.get("initial_balance", 1000.0)),
                        max_pending_bars=int(req_data.get("max_pending_bars", 96)),
                    )
                    self.send_json(result)
                except StrategyValidationError as e:
                    self.send_json({"error": str(e)}, status=400)
                except Exception as e:
                    self.send_json({"error": f"Test run failed: {e}"}, status=500)

            elif path == "/api/backtests/delete":
                summary_root = os.path.realpath(SUMMARY_DIR)
                if req_data.get("all"):
                    deleted = 0
                    locked = []
                    for f in glob.glob(os.path.join(SUMMARY_DIR, "*.csv")):
                        rf = os.path.realpath(f)
                        if not rf.startswith(summary_root + os.sep):
                            continue
                        try:
                            os.remove(rf)
                            deleted += 1
                        except OSError:
                            locked.append(os.path.basename(rf))
                    self.send_json({"status": "deleted", "deleted": deleted, "locked": locked})
                else:
                    raw_name = str(req_data.get("file", "") or "")
                    fname = os.path.basename(raw_name)
                    if not fname or not fname.endswith(".csv"):
                        self.send_json({"error": "Invalid backtest filename"}, status=400)
                        return
                    target = os.path.realpath(os.path.join(SUMMARY_DIR, fname))
                    if not target.startswith(summary_root + os.sep) or not os.path.exists(target):
                        self.send_json({"error": f"Backtest '{fname}' not found"}, status=404)
                        return
                    try:
                        os.remove(target)
                        self.send_json({"status": "deleted", "file": fname})
                    except OSError as e:
                        self.send_json({"error": f"Could not delete '{fname}': {e}"}, status=409)

            elif path == "/api/optimize":
                global opt_thread, opt_stop_event, opt_logs, opt_status, opt_result_info

                iterations = int(req_data.get("iterations", 60))
                strategies = req_data.get("strategies") or None
                if strategies is not None and not isinstance(strategies, list):
                    strategies = [strategies]

                raw_opt_sp = req_data.get("spread_points", None)
                opt_spread_points = None
                if raw_opt_sp not in (None, ""):
                    try:
                        opt_spread_points = max(0.0, float(raw_opt_sp))
                    except (TypeError, ValueError):
                        opt_spread_points = None

                opts = {
                    "symbol": req_data.get("symbol", "Volatility 100 Index"),
                    "timeframe": req_data.get("timeframe", "M5"),
                    "start_date": req_data.get("start_date", ""),
                    "end_date": req_data.get("end_date", ""),
                    "iterations": max(6, min(iterations, 500)),
                    "rr": req_data.get("rr", 5.0),
                    "risk_amount": req_data.get("risk_amount", 25.0),
                    "initial_balance": req_data.get("initial_balance", 1000.0),
                    "min_trades": req_data.get("min_trades", 5),
                    "strategies": strategies,
                    "trend_filter": str(req_data.get("trend_filter", "off") or "off"),
                    "optimize_trend": bool(req_data.get("optimize_trend", False)),
                    "trend_wing_min": max(0, min(100, int(req_data.get("trend_wing_min", 0)))),
                    "trend_wing_max": max(0, min(100, int(req_data.get("trend_wing_max", 20)))),
                    "allow_tight_sl": str(req_data.get("allow_tight_sl", "auto") or "auto"),
                    "spread_points": opt_spread_points,
                    "consolidation_filter": str(req_data.get("consolidation_filter", "off") or "off"),
                    "htf_bias": str(req_data.get("htf_bias", "off") or "off"),
                    "optimize_htf": bool(req_data.get("optimize_htf", False)),
                    "method": str(req_data.get("method", "bayesian") or "bayesian"),
                    "pop_size": max(8, min(500, int(req_data.get("pop_size", 40)))),
                    "generations": max(2, min(500, int(req_data.get("generations", 25)))),
                    "mutation_rate": max(0.02, min(0.8, float(req_data.get("mutation_rate", 0.18)))),
                    "fitness": str(req_data.get("fitness", "profit") or "profit"),
                }

                with log_lock:
                    opt_logs.clear()
                opt_stop_event.clear()
                opt_result_info = {}

                opt_thread = threading.Thread(
                    target=run_optimize_worker,
                    args=(opts,),
                    daemon=True
                )
                opt_thread.start()
                self.send_json({"status": "started", "message": "Optimizer launched."})

            elif path == "/api/stop-optimize":
                opt_stop_event.set()
                _opt_log("[WARN] Stop signal sent to optimizer.")
                self.send_json({"status": "stopping"})

            elif path == "/api/opt-history/delete":
                from currency.modules.param_optimizer import delete_opt_history
                record_id = req_data.get("id", "")
                delete_opt_history(record_id)
                self.send_json({"status": "deleted", "id": record_id})

            elif path == "/api/settings":
                try:
                    save_settings_raw(req_data)
                    self.send_json({"status": "saved"})
                except (ValueError, OSError) as e:
                    self.send_json({"error": str(e)}, status=400)

            elif path == "/api/set-files/save":
                try:
                    fname = _sanitize_set_filename(req_data.get("name", ""))
                    cfg = dict(req_data.get("config") or {})
                    # Enrich with current settings.json pivot & per_strategy_params if not supplied
                    sym = str(cfg.get("symbol", "") or "").split(",")[0].strip()
                    tf = str(cfg.get("timeframe", "M5") or "M5").strip()
                    strat = str(cfg.get("strategy", "") or "").strip()
                    cur_settings = get_settings_raw()
                    if isinstance(cur_settings, dict) and sym:
                        entry = cur_settings.get(f"{sym}_{tf}") or cur_settings.get(sym) or {}
                        if isinstance(entry, dict):
                            for pkey in ("polyorder", "window_length", "order"):
                                if pkey not in cfg and pkey in entry:
                                    cfg[pkey] = entry[pkey]
                            if not cfg.get("strategy_params"):
                                psp = entry.get("per_strategy_params") or {}
                                if isinstance(psp, dict) and strat in psp and isinstance(psp[strat], dict):
                                    cfg["strategy_params"] = dict(psp[strat])
                                elif isinstance(entry.get("strategy_params"), dict):
                                    cfg["strategy_params"] = dict(entry["strategy_params"])
                    os.makedirs(SET_FILES_DIR, exist_ok=True)
                    root = os.path.realpath(SET_FILES_DIR)
                    target = os.path.realpath(os.path.join(SET_FILES_DIR, fname))
                    if not target.startswith(root + os.sep):
                        self.send_json({"error": "Invalid path"}, status=400)
                        return
                    text = serialize_set_dict(cfg)
                    with open(target, "w", encoding="utf-8") as f:
                        f.write(text)
                    self.send_json({"status": "saved", "file": fname, "text": text})
                except (ValueError, OSError) as e:
                    self.send_json({"error": str(e)}, status=400)

            elif path == "/api/set-files/import":
                try:
                    text = str(req_data.get("text", "") or "")
                    parsed = parse_set_text(text)
                    apply_set_to_settings(parsed)
                    saved_file = None
                    if req_data.get("name"):
                        fname = _sanitize_set_filename(req_data.get("name"))
                        os.makedirs(SET_FILES_DIR, exist_ok=True)
                        root = os.path.realpath(SET_FILES_DIR)
                        target = os.path.realpath(os.path.join(SET_FILES_DIR, fname))
                        if target.startswith(root + os.sep):
                            with open(target, "w", encoding="utf-8") as f:
                                f.write(text)
                            saved_file = fname
                    self.send_json({"status": "imported", "file": saved_file, "config": parsed})
                except (ValueError, OSError) as e:
                    self.send_json({"error": str(e)}, status=400)

            elif path == "/api/set-files/delete":
                try:
                    fname = _sanitize_set_filename(req_data.get("file", ""))
                    root = os.path.realpath(SET_FILES_DIR)
                    target = os.path.realpath(os.path.join(SET_FILES_DIR, fname))
                    if not target.startswith(root + os.sep) or not os.path.exists(target):
                        self.send_json({"error": f"Set file '{fname}' not found"}, status=404)
                        return
                    os.remove(target)
                    self.send_json({"status": "deleted", "file": fname})
                except (ValueError, OSError) as e:
                    self.send_json({"error": str(e)}, status=400)

            else:
                self.send_json({"error": "Unknown endpoint"}, status=404)

        except Exception as e:
            self.send_json({"error": str(e)}, status=500)

    def send_json(self, data, status=200):
        try:
            import math

            def clean_nan(obj):
                if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
                    return 0.0
                elif isinstance(obj, dict):
                    return {k: clean_nan(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [clean_nan(v) for v in obj]
                return obj

            cleaned = clean_nan(data)
            body = json.dumps(cleaned).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            import traceback
            traceback.print_exc(file=sys.__stderr__)


def main():
    ThreadedHTTPServer.allow_reuse_address = True
    port = PORT
    server = None
    for p in range(port, port + 15):
        try:
            server = ThreadedHTTPServer(("", p), TerminalRequestHandler)
            port = p
            break
        except OSError:
            continue
    else:
        print("[!] Could not bind to any port.", flush=True)
        sys.exit(1)

    url = f"http://localhost:{port}"
    print("=" * 65, flush=True)
    print(f"  ECHELNET DERIV UNIFIED BOT & BACKTEST TERMINAL", flush=True)
    print(f"  URL: {url}", flush=True)
    print("=" * 65, flush=True)
    print("[*] Interactive Backtest & Terminal Engine active.", flush=True)
    print("[*] Server running permanently.\n", flush=True)

    if "--browser" in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    import time
    while True:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[*] Server stopped.", flush=True)
            break
        except Exception:
            time.sleep(0.2)

    if server:
        server.server_close()


if __name__ == "__main__":
    main()
