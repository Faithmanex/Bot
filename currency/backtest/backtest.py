from strategy import Strategy
import MetaTrader5 as mt5
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
from matplotlib.pyplot import show, plot
from scipy.signal import savgol_filter, argrelextrema
import numpy as np
from datetime import datetime, timedelta
import os
import pandas_ta as ta
import threading
import trading_pairs
import json

def load_settings(settings_file="c:/Users/DELL XPS 9360/Documents/GitHub/Bot/currency/backtest/settings.json"):
    with open(settings_file, "r") as file:
        settings = json.load(file)
    
    # Define default settings for symbols
    default_symbol_settings = {
        "polyorder": 6,
        "window_length": 7,
        "order": 5
    }

    # Ensure every symbol has settings, using defaults if necessary
    for symbol in trading_pairs.symbols:
        if symbol not in settings:
            settings[symbol] = default_symbol_settings
    
    return settings


settings = load_settings()

# Constants
history_data_dir = "history_data"
backtest_summary_dir = "/backtest_summary"
symbols = trading_pairs.symbols
timeframes = {
    # "M5": mt5.TIMEFRAME_M5,
    "M5": mt5.TIMEFRAME_M5,
}

start_time = pd.to_datetime("2024-01-01 00:00:00")
end_time = datetime.now()

# Ensure directories exist
os.makedirs(history_data_dir, exist_ok=True)
os.makedirs(backtest_summary_dir, exist_ok=True)

def initialize_mt5():
    if not mt5.initialize():
        print(f"MT5 initialization failed, error code = {mt5.last_error()}")
        return False
    return True

def shutdown_mt5():
    mt5.shutdown()

def get_historical_data(symbol, timeframe, timeframe_name, start_time, end_time):
    if not initialize_mt5():
        return

    rates = mt5.copy_rates_range(symbol, timeframe, start_time, end_time)
    if rates is None:
        print(f"No data retrieved, error code = {mt5.last_error()}")
        return

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    filename = os.path.join(history_data_dir, f"{symbol}_data_{timeframe_name}.csv")
    df.to_csv(filename, index=False)



def prep_data(symbol, timeframe_name, visualize=False):
    print(f"Preparing Data...")
    filename = os.path.join(history_data_dir, f"{symbol}_data_{timeframe_name}.csv")
    df = pd.read_csv(filename)
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    
    col_map = {col.lower(): col for col in df.columns}
    open_col = col_map.get("open", "open")
    high_col = col_map.get("high", "high")
    low_col = col_map.get("low", "low")
    close_col = col_map.get("close", "close")
    vol_col = col_map.get("tick_volume", col_map.get("volume", "tick_volume"))
    spread_col = col_map.get("spread", "spread")
    
    ohlcv_df = pd.DataFrame(index=df.index)
    ohlcv_df["Open"] = df[open_col]
    ohlcv_df["High"] = df[high_col]
    ohlcv_df["Low"] = df[low_col]
    ohlcv_df["Close"] = df[close_col]
    ohlcv_df["Volume"] = df[vol_col]
    if spread_col in df.columns:
        ohlcv_df["spread"] = df[spread_col]
    else:
        ohlcv_df["spread"] = 0.0
    
    if visualize:
        mpf.plot(ohlcv_df[["Open", "High", "Low", "Close", "Volume"]], type="candle", style="line", title=f"{symbol} {timeframe_name}", volume=True)
    
    return ohlcv_df


def clean_data(df, symbol, visualize=False):
    print(f"Cleaning Data...")
    # Check if symbol exists in settings, otherwise use default settings
    symbol_settings = settings.get(symbol, {"polyorder": 2, "window_length": 5})  # Default values
    
    # Extract settings for the symbol
    polyorder = symbol_settings["polyorder"]
    window_length = symbol_settings["window_length"]
    
    # Ensure df["Close"] is treated as a numpy array for efficiency
    close_prices = df["Close"].to_numpy()
    
    # Apply the Savitzky-Golay filter
    smoothed_close = savgol_filter(close_prices, window_length, polyorder)
    
    # Add smoothed close prices to DataFrame
    df["smoothed_close"] = smoothed_close
    
    print(f'window length = {window_length}')
    print(f'Poly order = {polyorder}')
    
    if visualize:
        plt.figure(figsize=(10, 5))
        plt.plot(df.index, close_prices, label="Close Price")
        plt.plot(df.index, smoothed_close, label="Smoothed Close Price")
        plt.legend()
        plt.show()


def detect_pivot_points(df, symbol, visualize=False):
    print("Detecting Pivots...")
    order = settings.get(symbol, {"order": 5})["order"]
    print(f'Order: {order}')
    smoothed_close = df["smoothed_close"].to_numpy()
    
    highs = argrelextrema(smoothed_close, np.greater, mode="clip", order=order)[0]
    lows = argrelextrema(smoothed_close, np.less, mode="clip", order=order)[0]

    # Causal confirmation delay (savgol half-window + extrema order).
    _wl = settings.get(symbol, {}).get("window_length", 7) if isinstance(settings.get(symbol, {}), dict) else 7
    _lag = int(order) + int(_wl) // 2
    for _src, _col, _pc in ((highs, "Is_High", "High"), (lows, "Is_Low", "Low")):
        for _i in _src:
            _j = _i + _lag
            if _j < len(df):
                df.loc[df.index[_j], _col] = df[_pc].iloc[_i]
    
    if visualize:
        apd = [
            mpf.make_addplot(df["Is_High"], scatter=True, markersize=30, marker="^", color="g"),
            mpf.make_addplot(df["Is_Low"], scatter=True, markersize=30, marker="v", color="r")
        ]
        mpf.plot(df, type="candle", addplot=apd, style="charles", title=f"{symbol} 1 Hour")


def calculate_drawdown(balance_series):
    balance_array = balance_series.to_numpy()
    drawdown = (np.maximum.accumulate(balance_array) - balance_array) / np.maximum.accumulate(balance_array)
    max_drawdown = drawdown.max()
    max_drawdown_amount = (np.maximum.accumulate(balance_array) - balance_array).max()
    return max_drawdown_amount, max_drawdown


def calculate_max_daily_drawdown(balance_df):
    balance_df['Date'] = balance_df['Occurrence'].dt.date
    daily_max_balance = balance_df.groupby('Date')['Balance'].max()
    daily_min_balance = balance_df.groupby('Date')['Balance'].min()
    daily_drawdown = (daily_max_balance - daily_min_balance) / daily_max_balance
    max_daily_drawdown = daily_drawdown.max()
    return max_daily_drawdown, daily_drawdown.idxmax()

def backtest(df, plot_df, RR, initial_balance, risk_amount, risk_type, symbol):
    print(f"Running Backtest...😁")

    balance = initial_balance
    results = []
    balance_history = []
    wins = 0
    losses = 0
    neither = 0

    if plot_df.empty:
        print(f"Starting Balance: {initial_balance}")
        print("Max Drawdown Amount: 0.0")
        print("Max Drawdown Percentage: 0.00%")
        print("Max Daily Drawdown: 0.00% on None")
        return pd.DataFrame(), 0, 0, 0, 0.0, 0.0, 0.0, None

    entries = plot_df['Entry'].values
    stop_losses = plot_df['Stop_Loss'].values
    take_profits = plot_df['Take_Profit'].values
    occurrences = plot_df['Occurence'].values

    high_prices = df['High'].values
    low_prices = df['Low'].values
    
    import MetaTrader5 as mt5
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"[ERROR] Symbol info for {symbol} could not be retrieved from MetaTrader 5. The bot must be fully online.")
    point_size = info.point
        
    raw_spreads = df['spread'].values if 'spread' in df.columns else np.zeros_like(low_prices)
    spread_prices = raw_spreads * point_size

    for idx, entry_price in enumerate(entries):
        stop_loss = stop_losses[idx]
        take_profit = take_profits[idx]
        occurrence_time = occurrences[idx]

        occurrence_index = df.index.get_loc(occurrence_time)
        entry_reached = False

        if risk_type == "percentage":
            Risk = (risk_amount / 100) * balance
        else:
            Risk = risk_amount

        subsequent_highs = high_prices[occurrence_index + 1:]
        subsequent_lows = low_prices[occurrence_index + 1:]
        subsequent_spreads = spread_prices[occurrence_index + 1:]

        is_buy = stop_loss < entry_price

        if is_buy:
            entry_reached_mask = (subsequent_lows + subsequent_spreads) <= entry_price
        else:
            entry_reached_mask = subsequent_highs >= entry_price

        if np.any(entry_reached_mask):
            entry_reached = True
            first_entry_index = np.argmax(entry_reached_mask)
            
            post_highs = subsequent_highs[first_entry_index:]
            post_lows = subsequent_lows[first_entry_index:]
            post_spreads = subsequent_spreads[first_entry_index:]

            if is_buy:
                stop_loss_reached_mask = post_lows <= stop_loss
                take_profit_reached_mask = post_highs >= take_profit
            else:
                stop_loss_reached_mask = (post_highs + post_spreads) >= stop_loss
                take_profit_reached_mask = (post_lows + post_spreads) <= take_profit

            if np.any(stop_loss_reached_mask):
                stop_loss_reached_index = np.argmax(stop_loss_reached_mask)
            else:
                stop_loss_reached_index = len(post_highs)

            if np.any(take_profit_reached_mask):
                take_profit_reached_index = np.argmax(take_profit_reached_mask)
            else:
                take_profit_reached_index = len(post_lows)

            if stop_loss_reached_index < take_profit_reached_index:
                balance -= Risk
                result = "SL"
                losses += 1
            elif take_profit_reached_index < stop_loss_reached_index:
                balance += Risk * RR
                result = "TP"
                wins += 1
            else:
                result = "Running"
        else:
            result = "Pending"
            neither += 1

        trade_result = {
            "Occurrence": occurrence_time,
            "Entry": entry_price,
            "Stop_Loss": stop_loss,
            "Take_Profit": take_profit,
            "Result": result,
            "Balance": balance,
        }

        balance_history.append({"Occurrence": occurrence_time, "Balance": balance})
        results.append(trade_result)

    backtest_df = pd.DataFrame(results)

    balance_series = pd.Series([entry['Balance'] for entry in balance_history])
    max_drawdown_amount, max_drawdown_percentage = calculate_drawdown(balance_series)

    balance_df = pd.DataFrame(balance_history)
    max_daily_drawdown, worst_day = calculate_max_daily_drawdown(balance_df)
    print(f"Starting Balance: {initial_balance}")
    print(f"Max Drawdown Amount: {max_drawdown_amount}")
    print(f"Max Drawdown Percentage: {max_drawdown_percentage * 100:.2f}%")
    print(f"Max Daily Drawdown: {max_daily_drawdown * 100:.2f}% on {worst_day}")

    return backtest_df, wins, losses, neither, max_drawdown_amount, max_drawdown_percentage, max_daily_drawdown, worst_day

def plot_balance_graph(backtest_results_df):
    plt.figure(figsize=(10, 6))
    plt.plot(backtest_results_df["Occurrence"], backtest_results_df["Balance"], marker="")
    plt.title("ACCOUNT GROWTH")
    plt.xlabel("Trade Time")
    plt.ylabel("Balance")
    plt.grid(True)
    plt.show()

def plot(trade, df, symbol):
    specific_datetime = trade.Occurence
    dfpl = df[specific_datetime - timedelta(days=7):specific_datetime + timedelta(days=20)]
    
    # Determine the key swing points that count for this trade
    pivots_before_trig = df.loc[:specific_datetime][df["Is_High"].notna() | df["Is_Low"].notna()]
    trade_pivot_timestamps = set(pivots_before_trig.index[-3:]) if len(pivots_before_trig) >= 3 else set(pivots_before_trig.index)

    trade_swings_series = pd.Series(np.nan, index=dfpl.index)
    other_swings_series = pd.Series(np.nan, index=dfpl.index)

    for t_idx in dfpl.index:
        val = np.nan
        if "Is_High" in df.columns and pd.notna(df.at[t_idx, "Is_High"]):
            val = df.at[t_idx, "Is_High"]
        elif "Is_Low" in df.columns and pd.notna(df.at[t_idx, "Is_Low"]):
            val = df.at[t_idx, "Is_Low"]

        if pd.notna(val):
            if t_idx in trade_pivot_timestamps:
                trade_swings_series[t_idx] = val
            else:
                other_swings_series[t_idx] = val

    apd = []
    if other_swings_series.notna().any():
        apd.append(mpf.make_addplot(other_swings_series, scatter=True, markersize=16, marker="o", color="#FF5252"))
    if trade_swings_series.notna().any():
        apd.append(mpf.make_addplot(trade_swings_series, scatter=True, markersize=80, marker="x", color="#FF1744"))

    mc = mpf.make_marketcolors(up="#00A3FF", down="#FF1744", edge="inherit", wick="inherit")
    style = mpf.make_mpf_style(marketcolors=mc, facecolor="#121212", edgecolor="#2C2C2C", figcolor="#121212", gridcolor="#222222")

    fig, axes = mpf.plot(
        dfpl,
        type="candle",
        style=style,
        title=f"{symbol}",
        warn_too_much_data=9999999999,
        addplot=apd if apd else None,
        vlines=[specific_datetime],
        hlines=dict(hlines=[trade.Stop_Loss, trade.Take_Profit, trade.Entry], colors=['r','g','b'], linestyle='-'),
        returnfig=True,
    )
    plt.show()

def main():
    # Initialization and setup
    if not mt5.initialize():
        print("initialize() failed")
        mt5.shutdown()
        return
    
    symbols = mt5.symbols_get(group="ForexMinor")
    if symbols is not None:
        print("Available Forex Minor Pairs:")
        for symbol in symbols:
            print(symbol.name)

    summary_results = []
    strategies = ["Noir"]
    all_backtest_results = []  # Added to store backtest results of all symbols


    for symbol in trading_pairs.symbols:
        for timeframe_name, timeframe in timeframes.items():
            print()
            print()
            print(f"Running backtest for {symbol} on {timeframe_name} timeframe...")

            # Data preparation and cleaning
            get_historical_data(symbol, timeframe, timeframe_name, start_time, end_time)
            df = prep_data(symbol, timeframe_name, visualize=False)
            clean_data(df, symbol)
            detect_pivot_points(df, symbol)

            for strategy_name in strategies:
                strategy = Strategy(df)
                plot_df = getattr(strategy, strategy_name)(RR=5)

                initial_balance = 100
                risk_amount = 10
                risk_type = "fixed"
                backtest_results_df, wins, losses, neither, max_drawdown_amount, max_drawdown_percentage, max_daily_drawdown, worst_day = backtest(
                    df, plot_df, RR=5, initial_balance=initial_balance, risk_amount=risk_amount, risk_type=risk_type, symbol=symbol
                )

                if backtest_results_df.empty:
                    final_balance = initial_balance
                    highest_count = 0
                    win_rate = 0.0
                else:
                    final_balance = backtest_results_df.iloc[-1]["Balance"]
                    if wins != 0:
                        win_rate = (wins / (wins + losses)) * 100
                    else:
                        win_rate = 0

                    current_count = 0
                    highest_count = 0

                    for i in range(len(backtest_results_df)):
                        if backtest_results_df.iloc[i]["Result"] == "SL":
                            current_count += 1
                            highest_count = max(highest_count, current_count)
                        else:
                            current_count = 0

                summary_results.append({
                    "Symbol": symbol,
                    # "Timeframe": timeframe_name,
                    # "Strategy": strategy_name,
                    "Wins": wins,
                    "Losses": losses,
                    "Neither": neither,
                    "Consecutive SL": highest_count,
                    "Final Balance": final_balance,
                    "Win Rate": win_rate,
                    # "Max Drawdown Amount": max_drawdown_amount,
                    # "Max Drawdown Percentage": max_drawdown_percentage * 100,
                    # "Max Daily Drawdown": max_daily_drawdown * 100,
                    # "Worst Day": worst_day
                })
                print(f"Final Balance: {final_balance}")
                # Append the backtest results of the current symbol to the all_backtest_results list
                if not backtest_results_df.empty:
                    backtest_results_df["Symbol"] = symbol  # Add a column to identify the symbol
                    all_backtest_results.append(backtest_results_df)  # Added to collect results
        
        # Uncomment this to plot balance chart
        # plot_balance_graph(backtest_results_df)

    # Combine all backtest results into a single DataFrame and save to CSV
    combined_backtest_df = pd.concat(all_backtest_results)  # Combine all results
    combined_backtest_df.to_csv(os.path.join(backtest_summary_dir, "all_backtest_results.csv"), index=False)  # Save to CSV

    summary_df = pd.DataFrame(summary_results)
    print(summary_df)
    summary_df.to_csv(os.path.join(backtest_summary_dir, "backtest_summary.csv"), index=False)

    # Uncomment to plot individual trades
    # for trade in plot_df.itertuples():
    #     plot(trade, df, symbol)

if __name__ == "__main__":
        main()
