#!/usr/bin/env python3
"""
Dedicated Optimizer for Structure 2 Strategy on Volatility Indices.
Runs Bayesian Optimization to tune Savitzky-Golay parameters (polyorder, window_length, order)
and Structure 2 parameters (min_expansion_ratio, ob_retrace_level, sl_fib).
Saves the optimal parameters to currency/settings.json.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
import argparse
from datetime import datetime, timedelta
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from currency.modules.param_optimizer import optimize
from currency.settings import load_settings, save_settings, BACKTEST_SUMMARY_DIR
from currency.unified_trading import analyze_symbol


def optimize_volatility_symbols(symbols=None, timeframes=None, n_iterations=30, n_initial=10, rr=5.0):
    if symbols is None:
        symbols = ["Volatility 100 Index", "Volatility 50 Index", "Volatility 25 Index", "Volatility 10 Index"]
    if timeframes is None:
        timeframes = ["M5", "M10"]

    results = []

    print("=" * 70)
    print("STARTING BAYESIAN OPTIMIZATION FOR STRUCTURE 2 ON VOLATILITY INDICES")
    print(f"Symbols: {', '.join(symbols)}")
    print(f"Timeframes: {', '.join(timeframes)}")
    print(f"Iterations per run: {n_iterations} ({n_initial} initial Sobol samples)")
    print(f"Risk-to-Reward: {rr}:1")
    print("=" * 70)

    for symbol in symbols:
        for tf in timeframes:
            print(f"\n>>> Optimizing {symbol} on {tf}...")
            
            # 1. Run baseline backtest before optimization
            before_res = analyze_symbol(symbol, live_trading=False, config={
                "timeframe": tf, "strategy": "Structure2", "rr": rr,
                "initial_balance": 1000.0, "risk_amount": 25.0, "risk_type": "fixed"
            })
            before_bal = before_res[0]["Final Balance"] if before_res else 1000.0
            before_wr = before_res[0]["Win Rate (%)"] if before_res else 0.0
            before_trades = before_res[0]["Total Trades"] if before_res else 0

            # 2. Run Bayesian Optimization
            best, history = optimize(
                symbol=symbol,
                timeframe=tf,
                n_iterations=n_iterations,
                n_initial=n_initial,
                rr=rr,
                strategies=["Structure2"],
                progress_callback=lambda msg: print(f"  {msg}")
            )

            if best:
                # Also save timeframe-specific key so both symbol and symbol_tf are updated
                cfg = load_settings()
                tf_key = f"{symbol}_{tf}"
                cfg[tf_key] = {
                    "polyorder": int(best["polyorder"]),
                    "window_length": int(best["window_length"]),
                    "order": int(best["order"]),
                    "best_strategy": "Structure2",
                    "strategy_params": {k: round(v, 4) for k, v in best.get("strategy_params", {}).items()}
                }
                save_settings(cfg)

                # 3. Run backtest after optimization to verify improvement
                after_res = analyze_symbol(symbol, live_trading=False, config={
                    "timeframe": tf, "strategy": "Structure2", "rr": rr,
                    "initial_balance": 1000.0, "risk_amount": 25.0, "risk_type": "fixed"
                })
                after_bal = after_res[0]["Final Balance"] if after_res else 1000.0
                after_wr = after_res[0]["Win Rate (%)"] if after_res else 0.0
                after_trades = after_res[0]["Total Trades"] if after_res else 0

                sp = best.get("strategy_params", {})
                results.append({
                    "Symbol": symbol,
                    "Timeframe": tf,
                    "Best P/W/O": f"P={best['polyorder']} W={best['window_length']} O={best['order']}",
                    "Min Expansion": sp.get("min_expansion_ratio", 0.10),
                    "OB Retrace": sp.get("ob_retrace_level", 1.0),
                    "SL Fib": sp.get("sl_fib", 0.272),
                    "Before Trades": before_trades,
                    "Before WR (%)": before_wr,
                    "Before Bal ($)": before_bal,
                    "After Trades": after_trades,
                    "After WR (%)": after_wr,
                    "After Bal ($)": after_bal,
                    "Profit Δ ($)": round(after_bal - before_bal, 2)
                })

    if results:
        res_df = pd.DataFrame(results)
        opt_csv_path = os.path.join(BACKTEST_SUMMARY_DIR, "structure2_optimization_comparison.csv")
        res_df.to_csv(opt_csv_path, index=False)
        print("\n" + "=" * 80)
        print("OPTIMIZATION RESULTS & BEFORE/AFTER COMPARISON")
        print("=" * 80)
        print(res_df.to_string(index=False))
        print(f"\n[REPORT] Detailed comparison saved to: {opt_csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize Structure 2 on Volatility Indices")
    parser.add_argument("--symbols", type=str, default="Volatility 100 Index,Volatility 50 Index,Volatility 25 Index,Volatility 10 Index")
    parser.add_argument("--timeframes", type=str, default="M5,M10")
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--initial", type=int, default=8)
    parser.add_argument("--rr", type=float, default=5.0)
    args = parser.parse_args()

    syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]

    optimize_volatility_symbols(
        symbols=syms,
        timeframes=tfs,
        n_iterations=args.iterations,
        n_initial=args.initial,
        rr=args.rr
    )
