#!/usr/bin/env python3
"""
Automated Batch Backtest Runner for Volatility Indices with Structure 2 Strategy.
Supports sweeping all 14 Volatility Indices across all timeframes (M1 to D1).
Generates consolidated CSV and HTML reports in backtest_summary/.
"""

import os
import sys
import argparse
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from currency.modules import trading_pairs
from currency.settings import load_settings, HISTORY_DATA_DIR, BACKTEST_SUMMARY_DIR
from currency.unified_trading import analyze_symbol, initialize_mt5, shutdown_mt5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Structure 2 Strategy Batch Backtest on Volatility Indices"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="all",
        help="Comma-separated symbols or 'all' for all 14 Volatility Indices",
    )
    parser.add_argument(
        "--timeframes",
        type=str,
        default="all",
        help="Comma-separated timeframes (e.g. M1,M5,M15,H1) or 'all' for M1 to D1",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="Structure2",
        help="Strategy to test (e.g. Structure2, Structure2_MTF, Noir)",
    )
    parser.add_argument(
        "--htf",
        type=str,
        default="H4",
        help="Higher Timeframe for Structure2_MTF (default: H4)",
    )
    parser.add_argument(
        "--rr",
        type=float,
        default=5.0,
        help="Risk-to-Reward ratio (default: 5.0)",
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=1000.0,
        help="Initial account balance (default: 1000.0)",
    )
    parser.add_argument(
        "--risk-amount",
        type=float,
        default=25.0,
        help="Risk amount per trade (default: 25.0)",
    )
    parser.add_argument(
        "--risk-type",
        type=str,
        choices=["fixed", "percentage"],
        default="fixed",
        help="Risk type (fixed or percentage)",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["Both", "Buys Only", "Sells Only"],
        default="Both",
        help="Allowed trade direction",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=60,
        help="Number of days to backtest (default: 60)",
    )
    return parser.parse_args()


def generate_html_report(df, output_path, config):
    """Generates an elegant HTML summary report."""
    total_trades = int(df["Total Trades"].sum()) if "Total Trades" in df.columns else 0
    total_wins = int(df["Wins"].sum()) if "Wins" in df.columns else 0
    total_losses = int(df["Losses"].sum()) if "Losses" in df.columns else 0
    overall_winrate = (total_wins / (total_wins + total_losses) * 100) if (total_wins + total_losses) > 0 else 0.0
    
    avg_balance = float(df["Final Balance"].mean()) if "Final Balance" in df.columns else config.get("initial_balance", 1000.0)
    profit = avg_balance - config.get("initial_balance", 1000.0)

    rows_html = ""
    for _, row in df.iterrows():
        wr = float(row.get("Win Rate (%)", 0.0))
        bal = float(row.get("Final Balance", 1000.0))
        bal_class = "profit" if bal >= config.get("initial_balance", 1000.0) else "loss"
        rows_html += f"""
        <tr>
            <td><strong>{row.get('Symbol', '')}</strong></td>
            <td><span class="badge tf">{row.get('Timeframe', '')}</span></td>
            <td>{row.get('Strategy', '')}</td>
            <td>{row.get('Total Trades', 0)}</td>
            <td style="color: #00E676;">{row.get('Wins', 0)}</td>
            <td style="color: #FF5252;">{row.get('Losses', 0)}</td>
            <td>{row.get('Neither', 0)}</td>
            <td><strong>{wr:.2f}%</strong></td>
            <td class="{bal_class}"><strong>${bal:,.2f}</strong></td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Volatility Indices - Structure 2 Backtest Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #121212;
            color: #EEEEEE;
            margin: 0;
            padding: 24px;
        }}
        .header {{
            background: #1E1E1E;
            padding: 20px 24px;
            border-radius: 8px;
            border-left: 4px solid #00ADB5;
            margin-bottom: 24px;
        }}
        .header h1 {{ margin: 0 0 8px 0; color: #00ADB5; font-size: 22px; }}
        .header p {{ margin: 0; color: #AAAAAA; font-size: 13px; }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .metric-card {{
            background: #1E1E1E;
            padding: 16px;
            border-radius: 8px;
            border: 1px solid #2C2C2C;
        }}
        .metric-card .title {{ font-size: 11px; text-transform: uppercase; color: #888; margin-bottom: 6px; }}
        .metric-card .value {{ font-size: 24px; font-weight: bold; color: #EEEEEE; }}
        .metric-card .value.profit {{ color: #00E676; }}
        .metric-card .value.loss {{ color: #FF5252; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #1E1E1E;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #2C2C2C;
            font-size: 13px;
        }}
        th, td {{
            padding: 12px 14px;
            text-align: left;
            border-bottom: 1px solid #2C2C2C;
        }}
        th {{
            background: #252525;
            color: #00ADB5;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }}
        tr:hover {{ background: #242424; }}
        .badge.tf {{
            background: #00ADB5;
            color: #121212;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 11px;
        }}
        td.profit {{ color: #00E676; }}
        td.loss {{ color: #FF5252; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>VOLATILITY INDICES &bull; STRUCTURE 2 PERFORMANCE REPORT</h1>
        <p>Strategy: Break of Structure (BOS) + Order Block Retest &bull; Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
    </div>

    <div class="metrics-grid">
        <div class="metric-card">
            <div class="title">Total Tested Setups</div>
            <div class="value">{len(df)} Pairs/TFs</div>
        </div>
        <div class="metric-card">
            <div class="title">Total Trades Executed</div>
            <div class="value">{total_trades}</div>
        </div>
        <div class="metric-card">
            <div class="title">Overall Win Rate</div>
            <div class="value">{overall_winrate:.2f}%</div>
        </div>
        <div class="metric-card">
            <div class="title">Average P/L per Run</div>
            <div class="value {'profit' if profit >= 0 else 'loss'}">${profit:+,.2f}</div>
        </div>
    </div>

    <table>
        <thead>
            <tr>
                <th>Symbol</th>
                <th>Timeframe</th>
                <th>Strategy</th>
                <th>Total Trades</th>
                <th>Wins</th>
                <th>Losses</th>
                <th>Neither</th>
                <th>Win Rate</th>
                <th>Final Balance</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[REPORT] Interactive HTML report saved to: {output_path}")


def run_batch_backtest():
    args = parse_args()
    
    os.makedirs(HISTORY_DATA_DIR, exist_ok=True)
    os.makedirs(BACKTEST_SUMMARY_DIR, exist_ok=True)

    # Determine symbols
    if args.symbols.strip().lower() in ["all", "volatility", "vols"]:
        symbols_list = getattr(trading_pairs, "volatility_indices", trading_pairs.symbols)
    else:
        symbols_list = [s.strip() for s in args.symbols.split(",") if s.strip()]

    # Determine timeframes
    if args.timeframes.strip().lower() in ["all", "all timeframes"]:
        tfs = ["M1", "M5", "M10", "M15", "M30", "H1", "H4", "D1"]
    else:
        tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]

    end_time = datetime.now()
    start_time = end_time - timedelta(days=args.days)

    config = {
        "symbols": symbols_list,
        "timeframe": ",".join(tfs),
        "strategy": args.strategy,
        "htf": args.htf,
        "rr": args.rr,
        "initial_balance": args.initial_balance,
        "risk_amount": args.risk_amount,
        "risk_type": args.risk_type,
        "direction": args.direction,
        "start_time": start_time,
        "end_time": end_time,
    }

    print("=" * 70)
    print(f"STARTING BATCH BACKTEST: {args.strategy.upper()}")
    print(f"Symbols ({len(symbols_list)}): {', '.join(symbols_list[:4])}{'...' if len(symbols_list) > 4 else ''}")
    print(f"Timeframes: {', '.join(tfs)}")
    print(f"Period: {start_time.strftime('%Y-%m-%d')} to {end_time.strftime('%Y-%m-%d')}")
    print(f"Risk: {args.risk_amount} ({args.risk_type}), RR: {args.rr}:1, Initial Balance: ${args.initial_balance:,.2f}")
    print("=" * 70)

    mt5_ok = initialize_mt5()
    if not mt5_ok:
        print("[INFO] MetaTrader 5 offline. Using local historical CSV datasets.")

    all_summary = []
    try:
        for idx, symbol in enumerate(symbols_list, 1):
            print(f"\n[{idx}/{len(symbols_list)}] Processing {symbol} across {len(tfs)} timeframes...")
            res = analyze_symbol(symbol, live_trading=False, config=config)
            if res:
                all_summary.extend(res)
    finally:
        if mt5_ok:
            shutdown_mt5()

    if not all_summary:
        print("\n[WARN] No backtest results were generated.")
        return

    summary_df = pd.DataFrame(all_summary)
    
    # Save CSV summary
    csv_path = os.path.join(BACKTEST_SUMMARY_DIR, f"{args.strategy.lower()}_batch_summary.csv")
    summary_df.to_csv(csv_path, index=False)
    # Also save standard backtest_summary.csv
    summary_df.to_csv(os.path.join(BACKTEST_SUMMARY_DIR, "backtest_summary.csv"), index=False)
    print(f"\n[REPORT] Consolidated CSV summary saved to: {csv_path}")

    # Generate HTML Report
    html_path = os.path.join(BACKTEST_SUMMARY_DIR, f"{args.strategy.lower()}_batch_report.html")
    generate_html_report(summary_df, html_path, config)

    # Print summary to stdout
    print("\n" + "=" * 70)
    print(f"BATCH BACKTEST COMPLETED - RESULTS SUMMARY ({len(summary_df)} tests)")
    print("=" * 70)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_batch_backtest()
