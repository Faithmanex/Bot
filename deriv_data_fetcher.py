"""
Deriv API Automated Data Fetcher (Forex & Synthetic Indices)
============================================================
Connects to Deriv's public WebSocket market data gateway to:
1. List available Forex pairs & Synthetic Indices (Volatility, Crash/Boom, Jump, Step)
2. Batch download historical data directly into history_data/ matching the bot's format
3. Fetch single symbols on any timeframe (M1, M5, M10, M15, M30, H1, H4, D1)
4. Stream live real-time ticks
"""

import asyncio
import argparse
import json
import os
import sys
from datetime import datetime, timezone
import pandas as pd
import websockets

DERIV_PUBLIC_WS_URI = "wss://api.derivws.com/trading/v1/options/ws/public"

TIMEFRAME_MAP = {
    "M1": 60,
    "M2": 120,
    "M3": 180,
    "M5": 300,
    "M10": 600,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H2": 7200,
    "H4": 14400,
    "H8": 28800,
    "D1": 86400,
}

# Mapping of Deriv underlying symbols to their bot-expected display names / filenames
SYMBOL_INFO = {
    # Volatility Indices
    "R_10": "Volatility 10 Index",
    "1HZ10V": "Volatility 10 (1s) Index",
    "R_25": "Volatility 25 Index",
    "1HZ25V": "Volatility 25 (1s) Index",
    "R_50": "Volatility 50 Index",
    "1HZ50V": "Volatility 50 (1s) Index",
    "R_75": "Volatility 75 Index",
    "1HZ75V": "Volatility 75 (1s) Index",
    "R_100": "Volatility 100 Index",
    "1HZ100V": "Volatility 100 (1s) Index",
    "1HZ15V": "Volatility 15 (1s) Index",
    "1HZ30V": "Volatility 30 (1s) Index",
    "1HZ90V": "Volatility 90 (1s) Index",
    # Crash / Boom
    "CRASH300N": "Crash 300 Index",
    "CRASH500": "Crash 500 Index",
    "CRASH1000": "Crash 1000 Index",
    "CRASH150N": "Crash 150 Index",
    "CRASH600": "Crash 600 Index",
    "CRASH900": "Crash 900 Index",
    "BOOM300N": "Boom 300 Index",
    "BOOM500": "Boom 500 Index",
    "BOOM1000": "Boom 1000 Index",
    "BOOM150N": "Boom 150 Index",
    "BOOM600": "Boom 600 Index",
    "BOOM900": "Boom 900 Index",
    # Jump & Step & Range Break
    "JD10": "Jump 10 Index",
    "JD25": "Jump 25 Index",
    "JD50": "Jump 50 Index",
    "JD75": "Jump 75 Index",
    "JD100": "Jump 100 Index",
    "stpRNG": "Step Index 100",
    "stpRNG2": "Step Index 200",
    "stpRNG3": "Step Index 300",
    "stpRNG4": "Step Index 400",
    "stpRNG5": "Step Index 500",
    "RB100": "Range Break 100 Index",
    "RB200": "Range Break 200 Index",
    # Forex
    "frxEURUSD": "EURUSD",
    "frxGBPUSD": "GBPUSD",
    "frxUSDJPY": "USDJPY",
    "frxAUDUSD": "AUDUSD",
    "frxUSDCAD": "USDCAD",
    "frxUSDCHF": "USDCHF",
    "frxNZDUSD": "NZDUSD",
    "frxEURAUD": "EURAUD",
    "frxEURCAD": "EURCAD",
    "frxEURCHF": "EURCHF",
    "frxEURGBP": "EURGBP",
    "frxEURJPY": "EURJPY",
    "frxEURNZD": "EURNZD",
    "frxGBPAUD": "GBPAUD",
    "frxGBPCAD": "GBPCAD",
    "frxGBPCHF": "GBPCHF",
    "frxGBPJPY": "GBPJPY",
    "frxGBPNZD": "GBPNZD",
    "frxAUDCAD": "AUDCAD",
    "frxAUDCHF": "AUDCHF",
    "frxAUDJPY": "AUDJPY",
    "frxAUDNZD": "AUDNZD",
    "frxNZDJPY": "NZDJPY",
    "frxUSDMXN": "USDMXN",
    "frxUSDPLN": "USDPLN",
}

# Reverse lookup for user shortcuts
ALIASES = {}
for code, name in SYMBOL_INFO.items():
    ALIASES[code.upper()] = code
    ALIASES[name.upper()] = code
    clean = name.upper().replace(" ", "").replace("INDEX", "").replace("(", "").replace(")", "")
    ALIASES[clean] = code
# Additional shortcuts
ALIASES.update({
    "V10": "R_10", "VOL10": "R_10",
    "V25": "R_25", "VOL25": "R_25",
    "V50": "R_50", "VOL50": "R_50",
    "V75": "R_75", "VOL75": "R_75",
    "V100": "R_100", "VOL100": "R_100",
    "CRASH300": "CRASH300N", "BOOM300": "BOOM300N",
})


def resolve_symbol(symbol: str) -> str:
    norm = symbol.strip().upper().replace(" ", "").replace("/", "").replace("-", "")
    if norm in ALIASES:
        return ALIASES[norm]
    if len(norm) == 6 and not norm.startswith("FRX"):
        frx_candidate = f"frx{norm}"
        if frx_candidate in SYMBOL_INFO:
            return frx_candidate
    return symbol


def get_filename_for_symbol(deriv_code: str, timeframe: str) -> str:
    display_name = SYMBOL_INFO.get(deriv_code, deriv_code.replace("frx", ""))
    return f"{display_name}_data_{timeframe}.csv"


async def fetch_candles_for_symbol(ws, deriv_code: str, timeframe: str, count: int = 1000) -> pd.DataFrame:
    granularity = TIMEFRAME_MAP.get(timeframe, 300)
    req = {
        "ticks_history": deriv_code,
        "style": "candles",
        "granularity": granularity,
        "count": min(count, 5000),
        "end": "latest",
        "adjust_start_time": 1,
    }
    await ws.send(json.dumps(req))
    resp = json.loads(await ws.recv())

    if "error" in resp:
        raise RuntimeError(resp["error"].get("message"))

    candles = resp.get("candles", [])
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    df["time"] = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")

    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
    }
    df = df.rename(columns=rename_map)
    df["Volume"] = 100  # Synthetics/Deriv tick proxy volume
    df["spread"] = 0.0

    cols = ["time", "Open", "High", "Low", "Close", "Volume", "spread"]
    return df[cols]


async def run_batch_download(category: str = "volatility", timeframes=("M5",), count: int = 1000, output_dir: str = "history_data"):
    os.makedirs(output_dir, exist_ok=True)

    if category == "volatility":
        codes = ["R_10", "1HZ10V", "R_25", "1HZ25V", "R_50", "1HZ50V", "R_75", "1HZ75V", "R_100", "1HZ100V"]
    elif category == "crash_boom":
        codes = ["CRASH300N", "CRASH500", "CRASH1000", "BOOM300N", "BOOM500", "BOOM1000"]
    elif category == "jump":
        codes = ["JD10", "JD25", "JD50", "JD75", "JD100"]
    elif category == "synthetic":
        codes = ["R_10", "1HZ10V", "R_25", "1HZ25V", "R_50", "1HZ50V", "R_75", "1HZ75V", "R_100", "1HZ100V",
                 "CRASH300N", "CRASH500", "CRASH1000", "BOOM300N", "BOOM500", "BOOM1000",
                 "JD10", "JD25", "JD50", "JD75", "JD100"]
    elif category == "forex":
        codes = ["frxEURUSD", "frxGBPUSD", "frxUSDJPY", "frxAUDUSD", "frxUSDCAD", "frxUSDCHF", "frxNZDUSD",
                 "frxEURGBP", "frxEURJPY", "frxGBPJPY"]
    elif category == "all":
        codes = list(SYMBOL_INFO.keys())
    else:
        print(f"[!] Unknown category '{category}'. Options: volatility, crash_boom, jump, synthetic, forex, all")
        return

    print(f"[*] Connecting to Deriv WebSocket API...")
    async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
        total_tasks = len(codes) * len(timeframes)
        completed = 0

        print(f"[*] Starting download for {len(codes)} symbols across {timeframes} ({count} candles each)...")
        print("-" * 65)

        for tf in timeframes:
            for code in codes:
                disp_name = SYMBOL_INFO.get(code, code)
                filename = get_filename_for_symbol(code, tf)
                filepath = os.path.join(output_dir, filename)

                try:
                    df = await fetch_candles_for_symbol(ws, code, tf, count=count)
                    completed += 1
                    if not df.empty:
                        df.to_csv(filepath, index=False)
                        print(f"[{completed}/{total_tasks}] [OK] {disp_name:<26} ({tf}) -> {len(df)} bars -> {filename}")
                    else:
                        print(f"[{completed}/{total_tasks}] [EMPTY] {disp_name:<26} ({tf}) No data returned")
                except Exception as e:
                    completed += 1
                    print(f"[{completed}/{total_tasks}] [FAIL] {disp_name:<26} ({tf}) Error: {e}")

                # Slight delay to avoid hitting Deriv rate limits
                await asyncio.sleep(0.2)

    print("-" * 65)
    print(f"[OK] Batch download complete! Data saved to '{output_dir}/'.")


async def stream_live_ticks(symbol: str = "R_100", max_ticks: int = 10):
    resolved = resolve_symbol(symbol)
    name = SYMBOL_INFO.get(resolved, resolved)
    print(f"[*] Subscribing to live ticks for {name} ({resolved})...")
    async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
        req = {"ticks": resolved, "subscribe": 1}
        await ws.send(json.dumps(req))

        count = 0
        async for msg in ws:
            data = json.loads(msg)
            if "error" in data:
                print(f"[!] Error: {data['error'].get('message')}")
                break
            if data.get("msg_type") == "tick":
                tick = data.get("tick", {})
                quote = tick.get("quote")
                epoch = tick.get("epoch")
                dt = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{dt}] {name} ({resolved}) -> {quote}")
                count += 1
                if max_ticks and count >= max_ticks:
                    print(f"[*] Stream finished ({max_ticks} ticks received).")
                    break


def main():
    parser = argparse.ArgumentParser(description="Deriv API Data Fetcher for Forex & Synthetics")
    parser.add_argument("--batch", type=str, choices=["volatility", "crash_boom", "jump", "synthetic", "forex", "all"],
                        help="Batch download datasets (volatility, crash_boom, jump, synthetic, forex, all)")
    parser.add_argument("--download", type=str, metavar="SYMBOL",
                        help="Single symbol to download (e.g. EURUSD, R_100, CRASH300, 1HZ10V)")
    parser.add_argument("--tf", type=str, default="M5", help="Timeframe or comma-separated timeframes (default: M5)")
    parser.add_argument("--count", type=int, default=1000, help="Number of candles to fetch (default: 1000, max: 5000)")
    parser.add_argument("--stream", type=str, metavar="SYMBOL", help="Stream live real-time ticks")
    parser.add_argument("--ticks-count", type=int, default=10, help="Ticks count to stream before stop")

    args = parser.parse_args()

    timeframes = [t.strip().upper() for t in args.tf.split(",") if t.strip()]

    if args.batch:
        asyncio.run(run_batch_download(
            category=args.batch,
            timeframes=timeframes,
            count=args.count,
        ))
    elif args.download:
        resolved = resolve_symbol(args.download)
        disp_name = SYMBOL_INFO.get(resolved, resolved)
        print(f"[*] Downloading {args.count} candles for {disp_name} ({resolved}) on {timeframes}...")
        async def single_download():
            async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
                for tf in timeframes:
                    df = await fetch_candles_for_symbol(ws, resolved, tf, count=args.count)
                    if not df.empty:
                        fn = get_filename_for_symbol(resolved, tf)
                        fp = os.path.join("history_data", fn)
                        df.to_csv(fp, index=False)
                        print(f"[OK] Saved {len(df)} candles to {fp}")
                        print(df.tail(3))
        asyncio.run(single_download())
    elif args.stream:
        asyncio.run(stream_live_ticks(symbol=args.stream, max_ticks=args.ticks_count))
    else:
        # Default action when run with no args: download volatility batch
        print("[*] No arguments specified. Starting batch download for key Volatility Indices (M5, 1000 candles)...")
        asyncio.run(run_batch_download(category="volatility", timeframes=["M5"], count=1000))


if __name__ == "__main__":
    main()
