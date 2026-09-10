"""
Deriv API Forex Data Fetcher
=============================
Connects to Deriv's public WebSocket market data gateway to:
1. List all available Forex currency pairs
2. Fetch historical OHLC candlestick data (M1, M5, M15, M30, H1, H4, D1)
3. Stream live real-time ticks
4. Save historical data directly to CSV in the project's history_data folder
"""

import asyncio
import argparse
import json
import os
import sys
from datetime import datetime, timezone
import pandas as pd
import websockets

# Deriv public market data gateway (no auth token required for public price data)
DERIV_PUBLIC_WS_URI = "wss://api.derivws.com/trading/v1/options/ws/public"

# Timeframe to Granularity (in seconds)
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


async def get_forex_symbols():
    async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
        req = {"active_symbols": "brief"}
        await ws.send(json.dumps(req))
        resp = json.loads(await ws.recv())

        symbols = resp.get("active_symbols", [])
        forex_symbols = [s for s in symbols if s.get("market") == "forex"]
        return forex_symbols


async def get_historical_candles(
    symbol: str = "frxEURUSD",
    timeframe: str = "M5",
    count: int = 1000,
    end: str = "latest",
    save_to_csv: bool = False,
    output_dir: str = "history_data",
) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_MAP:
        valid_tf = ", ".join(TIMEFRAME_MAP.keys())
        raise ValueError(f"Invalid timeframe '{timeframe}'. Valid options are: {valid_tf}")

    granularity = TIMEFRAME_MAP[timeframe]

    async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
        req = {
            "ticks_history": symbol,
            "style": "candles",
            "granularity": granularity,
            "count": min(count, 5000),
            "end": end,
            "adjust_start_time": 1,
        }
        await ws.send(json.dumps(req))
        resp = json.loads(await ws.recv())

        if "error" in resp:
            raise RuntimeError(f"Deriv API error: {resp['error'].get('message')}")

        candles = resp.get("candles", [])
        if not candles:
            print(f"[!] No candles returned for {symbol} ({timeframe}).")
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
        columns_order = ["time", "Open", "High", "Low", "Close", "epoch"]
        df = df[[col for col in columns_order if col in df.columns]]

        if save_to_csv:
            os.makedirs(output_dir, exist_ok=True)
            clean_name = symbol.replace("frx", "")
            filepath = os.path.join(output_dir, f"{clean_name}_data_{timeframe}.csv")
            df.to_csv(filepath, index=False)
            print(f"[OK] Saved {len(df)} candles to {filepath}")

        return df


async def stream_forex_ticks(symbol: str = "frxEURUSD", max_ticks: int = 10):
    print(f"[*] Subscribing to live ticks for {symbol} on Deriv API...")
    async with websockets.connect(DERIV_PUBLIC_WS_URI) as ws:
        req = {
            "ticks": symbol,
            "subscribe": 1,
        }
        await ws.send(json.dumps(req))

        received_count = 0
        async for message in ws:
            data = json.loads(message)
            if "error" in data:
                print(f"[!] Error: {data['error'].get('message')}")
                break

            if data.get("msg_type") == "tick":
                tick = data.get("tick", {})
                quote = tick.get("quote")
                epoch = tick.get("epoch")
                dt = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{dt}] {symbol} -> {quote}")
                received_count += 1
                if max_ticks and received_count >= max_ticks:
                    print(f"[*] Reached max tick limit ({max_ticks}). Disconnecting...")
                    break


def main():
    parser = argparse.ArgumentParser(description="Deriv API Forex Data Tool")
    parser.add_argument("--symbols", action="store_true", help="List all available Forex pairs")
    parser.add_argument("--download", type=str, metavar="SYMBOL", help="Forex symbol to fetch (e.g. frxEURUSD)")
    parser.add_argument("--tf", type=str, default="M5", help="Timeframe (M1, M5, M15, M30, H1, H4, D1)")
    parser.add_argument("--count", type=int, default=100, help="Number of candles to fetch (default: 100)")
    parser.add_argument("--save", action="store_true", help="Save downloaded data to CSV in history_data/")
    parser.add_argument("--stream", type=str, metavar="SYMBOL", help="Stream live ticks (e.g. frxEURUSD)")
    parser.add_argument("--ticks-count", type=int, default=10, help="Number of ticks to stream before exit")

    args = parser.parse_args()

    if args.symbols:
        print("[*] Fetching active Forex symbols from Deriv...")
        symbols = asyncio.run(get_forex_symbols())
        print(f"\nFound {len(symbols)} Forex currency pairs:\n" + "-" * 40)
        for s in sorted(symbols, key=lambda x: x.get("underlying_symbol", "")):
            code = s.get("underlying_symbol")
            name = s.get("underlying_symbol_name")
            open_status = "Open" if s.get("exchange_is_open") == 1 else "Closed"
            print(f"{code:<12} | {name:<12} | Status: {open_status}")

    elif args.download:
        symbol = args.download
        if not symbol.startswith("frx"):
            symbol = f"frx{symbol}"
        print(f"[*] Fetching {args.count} {args.tf} candles for {symbol}...")
        df = asyncio.run(get_historical_candles(
            symbol=symbol,
            timeframe=args.tf,
            count=args.count,
            save_to_csv=args.save,
        ))
        if not df.empty:
            print("\nPreview of fetched data:")
            print(df.tail())

    elif args.stream:
        symbol = args.stream
        if not symbol.startswith("frx"):
            symbol = f"frx{symbol}"
        asyncio.run(stream_forex_ticks(symbol=symbol, max_ticks=args.ticks_count))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
