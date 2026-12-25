import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.signal import savgol_filter, argrelextrema
from scipy.stats import qmc
import json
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
        @staticmethod
        def initialize(*args, **kwargs): return False
        @staticmethod
        def shutdown(): pass
        @staticmethod
        def symbol_info(symbol): return None
        @staticmethod
        def last_error(): return "MT5 not available"
    mt5 = MockMT5()

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

from .strategy_registry import NON_SAVGOL_STRATEGIES as _NON_SAVGOL_STRATEGIES, is_market_entry_strategy as _is_market_entry_strategy
from .strategy import Strategy
from ..settings import load_settings, save_settings, get_path, HISTORY_DATA_DIR, OPT_HISTORY_PATH

STRATEGY_PARAM_DEFAULTS = {
    "Noir": {"min_swing_low_ratio": 1.1, "max_swing_low_ratio": 3.0,
             "min_swing_high_ratio": 1.2, "max_swing_high_ratio": 3.0, "sl_mult": 1.1},
    "BreakerBlock": {"min_range_ratio": 2.0, "sl_fib": 0.272},
    "DoubleTop": {"min_range_ratio": 2.0, "sl_fib": 0.272, "tolerance": 0.02},
    "TripleTop": {"min_range_ratio": 2.0, "sl_fib": 0.272},
    "Structure2": {
        "min_expansion_ratio": 0.10,
        "ob_retrace_level": 1.0,
        "sl_fib": 0.272,
    },
    "Structure2_MTF": {
        "min_expansion_ratio": 0.10,
        "ob_retrace_level": 1.0,
        "sl_fib": 0.272,
    },
    "TurtleSoup": {
        "min_sweep_pips": 5,
        "max_sweep_pips": 30,
    },
    "SH_BMS_RTO": {
        "max_bms_age_bars": 48,
    },
    "SMS_BMS_RTO": {
        "max_bms_age_bars": 48,
    },
    "DiscountPremium": {
        "min_sl_pips": 10,
    },
    "AMD_MTF": {},
    "ChochPullbackRetest": {},
    "ChochScalper": {
        "wing": 2,
        "eqh_tol_atr": 1.2,
        "close_tol_frac": 0.20,
        "min_leg_atr": 0.30,
        "expiry_bars": 24,
        "sl_buffer_atr": 0.05,
    },
    "MTF_TrendBreakout": {
        "lookback": 15,
        "structure_lookback": 0,
        "max_bar_atr": 0.0,
        "max_breakout_pen_atr": 0.0,
        "min_trend_bars_frac": 0.0,
        "min_liq_room_atr": 0.0,
        "avoid_eq_ahead": 0,
        "sl_atr": 1.8,
        "swing_wing": 2,
        "sl_buffer_atr": 0.15,
        "chop_max": 60.0,
        "htf1_fast": 20,
        "htf1_slow": 50,
    },
    "LuxAlgoSMC": {
        "swings_length": 50,
        "lux_ob_retrace_level": 0.5,
        "sl_buffer_fib": 0.272,
        "min_sl_units": 1.0,
        "min_leg_units": 1.0,
    },
}

STRATEGY_PARAM_BOUNDS = {
    "Noir": {"min_swing_low_ratio": (1.0, 2.0), "max_swing_low_ratio": (2.0, 5.0),
             "min_swing_high_ratio": (1.0, 2.5), "max_swing_high_ratio": (2.0, 5.0), "sl_mult": (1.0, 2.5)},
    "BreakerBlock": {"min_range_ratio": (1.0, 4.0), "sl_fib": (0.1, 0.6)},
    "DoubleTop": {"min_range_ratio": (1.0, 4.0), "sl_fib": (0.1, 0.6), "tolerance": (0.005, 0.05)},
    "TripleTop": {"min_range_ratio": (1.0, 4.0), "sl_fib": (0.1, 0.6)},
    "Structure2": {
        "min_expansion_ratio": (0.0, 0.5),
        "ob_retrace_level": (0.5, 1.0),
        "sl_fib": (0.05, 0.5),
    },
    "Structure2_MTF": {
        "min_expansion_ratio": (0.0, 0.5),
        "ob_retrace_level": (0.5, 1.0),
        "sl_fib": (0.05, 0.5),
    },
    "TurtleSoup": {
        "min_sweep_pips": (3, 10),
        "max_sweep_pips": (15, 50),
    },
    "SH_BMS_RTO": {
        "max_bms_age_bars": (24, 96),
    },
    "SMS_BMS_RTO": {
        "max_bms_age_bars": (24, 96),
    },
    "DiscountPremium": {
        "min_sl_pips": (5, 20),
    },
    "AMD_MTF": {},
    "ChochPullbackRetest": {},
    "ChochScalper": {
        "wing": (1, 8),
        "eqh_tol_atr": (0.4, 3.5),
        "close_tol_frac": (0.05, 0.55),
        "min_leg_atr": (0.05, 1.20),
        "expiry_bars": (6, 60),
        "sl_buffer_atr": (0.02, 0.35),
    },
    "MTF_TrendBreakout": {
        "lookback": (10, 30),
        "structure_lookback": (0, 60),
        "max_bar_atr": (0.0, 2.5),
        "max_breakout_pen_atr": (0.0, 1.0),
        "min_trend_bars_frac": (0.0, 0.9),
        "min_liq_room_atr": (0.0, 12.0),
        "avoid_eq_ahead": (0, 1),
        "sl_atr": (1.2, 2.8),
        "swing_wing": (1, 8),
        "sl_buffer_atr": (0.05, 0.50),
        "chop_max": (50.0, 70.0),
        "htf1_fast": (10, 30),
        "htf1_slow": (35, 80),
    },
    "LuxAlgoSMC": {
        "swings_length": (20, 100),
        "lux_ob_retrace_level": (0.0, 1.0),
        "sl_buffer_fib": (0.1, 0.6),
        "min_sl_units": (0.5, 3.0),
        "min_leg_units": (0.25, 3.0),
    },
}

class ParameterizedStrategy:
    def __init__(self, dataframe, params=None, symbol=None):
        if params is None:
            params = {}
        self.dataframe = dataframe
        self.symbol = symbol
        self._sp = {**STRATEGY_PARAM_DEFAULTS.get("Noir", {}), **params}
        if "Is_High" in dataframe.columns and "Is_Low" in dataframe.columns:
            mask = dataframe["Is_High"].notna() | dataframe["Is_Low"].notna()
            self.new_df = dataframe.loc[mask].copy()
            self.new_df['low_shift_0'] = self.new_df['Is_Low'].shift(0)
            self.new_df['low_shift_1'] = self.new_df['Is_Low'].shift(1)
            self.new_df['low_shift_2'] = self.new_df['Is_Low'].shift(2)
            self.new_df['low_shift_3'] = self.new_df['Is_Low'].shift(3)
            self.new_df['low_shift_4'] = self.new_df['Is_Low'].shift(4)
            self.new_df['low_shift_5'] = self.new_df['Is_Low'].shift(5)

            self.new_df['high_shift_0'] = self.new_df['Is_High'].shift(0)
            self.new_df['high_shift_1'] = self.new_df['Is_High'].shift(1)
            self.new_df['high_shift_2'] = self.new_df['Is_High'].shift(2)
            self.new_df['high_shift_3'] = self.new_df['Is_High'].shift(3)
            self.new_df['high_shift_4'] = self.new_df['Is_High'].shift(4)
            self.new_df['high_shift_5'] = self.new_df['Is_High'].shift(5)
        else:
            self.new_df = pd.DataFrame()

    def configure(self, strategy_name, params):
        merged = STRATEGY_PARAM_DEFAULTS.get(strategy_name, {}).copy()
        merged.update(params)
        self._sp = merged

    def Noir(self, RR):
        sp = self._sp
        min_sl = sp["min_swing_low_ratio"]
        max_sl = sp["max_swing_low_ratio"]
        min_sh = sp["min_swing_high_ratio"]
        max_sh = sp["max_swing_high_ratio"]
        slm = sp["sl_mult"]
        conditions = (
            self.new_df['low_shift_0'].notna() &
            self.new_df['low_shift_2'].notna() &
            self.new_df['low_shift_4'].notna() &
            self.new_df['high_shift_1'].notna() &
            self.new_df['high_shift_3'].notna() &
            self.new_df['high_shift_5'].notna() &
            (self.new_df['low_shift_0'] < self.new_df['low_shift_2']) &
            (self.new_df['low_shift_4'] > self.new_df['low_shift_2']) &
            (self.new_df['high_shift_1'] < self.new_df['high_shift_3']) &
            ((self.new_df['low_shift_2'] - self.new_df['low_shift_0']) > (min_sl * (self.new_df['high_shift_1'] - self.new_df['low_shift_2']))) &
            ((self.new_df['low_shift_2'] - self.new_df['low_shift_0']) < (max_sl * (self.new_df['high_shift_1'] - self.new_df['low_shift_2']))) &
            ((self.new_df['high_shift_3'] - self.new_df['low_shift_2']) > (min_sh * (self.new_df['high_shift_3'] - self.new_df['low_shift_4']))) &
            ((self.new_df['high_shift_3'] - self.new_df['low_shift_2']) < (max_sh * (self.new_df['high_shift_3'] - self.new_df['low_shift_4'])))
        )
        new_df_filtered = self.new_df[conditions]
        occurences, entries, stop_losses, take_profits = [], [], [], []
        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_4']
            entry_price = new_df_filtered['high_shift_5']
            stop_loss = new_df_filtered['high_shift_5'] + (block_range * slm)
            take_profit = entry_price - ((stop_loss - entry_price) * RR)
            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()
        plot_df = pd.DataFrame({"Occurence": occurences, "Entry": entries,
                                "Stop_Loss": stop_losses, "Take_Profit": take_profits})
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"])
        return plot_df

    def BreakerBlock(self, RR):
        sp = self._sp
        min_range = sp["min_range_ratio"]
        sl_fib = sp["sl_fib"]
        conditions = (
            self.new_df['low_shift_0'].notna() &
            self.new_df['low_shift_2'].notna() &
            self.new_df['low_shift_4'].notna() &
            self.new_df['high_shift_1'].notna() &
            self.new_df['high_shift_3'].notna() &
            (self.new_df['low_shift_0'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_2'] < self.new_df['high_shift_1']) &
            (self.new_df['high_shift_3'] > self.new_df['low_shift_2']) &
            (self.new_df['low_shift_0'] < self.new_df['low_shift_2']) &
            (self.new_df['high_shift_3'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_4'] < self.new_df['low_shift_2']) &
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (min_range * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )
        new_df_filtered = self.new_df[conditions]
        occurences, entries, stop_losses, take_profits = [], [], [], []
        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_2']
            entry_price = new_df_filtered['low_shift_2']
            stop_loss = new_df_filtered['high_shift_1'] + (block_range * sl_fib)
            take_profit = entry_price - ((stop_loss - entry_price) * RR)
            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()
        plot_df = pd.DataFrame({"Occurence": occurences, "Entry": entries,
                                "Stop_Loss": stop_losses, "Take_Profit": take_profits})
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"])
        return plot_df

    def DoubleTop(self, RR):
        sp = self._sp
        min_range = sp["min_range_ratio"]
        sl_fib = sp["sl_fib"]
        tol = sp["tolerance"]
        conditions = (
            self.new_df['low_shift_0'].notna() &
            self.new_df['low_shift_2'].notna() &
            self.new_df['low_shift_4'].notna() &
            self.new_df['high_shift_1'].notna() &
            self.new_df['high_shift_3'].notna() &
            (self.new_df['low_shift_0'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_2'] < self.new_df['high_shift_1']) &
            (self.new_df['high_shift_3'] > self.new_df['low_shift_2']) &
            (self.new_df['low_shift_0'] < self.new_df['low_shift_2']) &
            (self.new_df['high_shift_3'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_4'] < self.new_df['low_shift_2']) &
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (min_range * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )
        new_df_filtered = self.new_df[conditions]
        occurences, entries, stop_losses, take_profits = [], [], [], []
        if not new_df_filtered.empty:
            lower_tolerance = new_df_filtered['high_shift_3'] - (new_df_filtered['low_shift_2'] * np.tan(tol))
            upper_tolerance = new_df_filtered['high_shift_3'] + (new_df_filtered['low_shift_2'] * np.tan(tol))
            mask = (upper_tolerance >= new_df_filtered['high_shift_1']) & (new_df_filtered['high_shift_1'] >= lower_tolerance)
            valid_df = new_df_filtered[mask]
            if not valid_df.empty:
                occurences = valid_df.index.tolist()
                block_range = valid_df['high_shift_3'] - valid_df['low_shift_2']
                entry_price = valid_df['low_shift_2'] - block_range
                stop_loss = valid_df['high_shift_1'] + (block_range * sl_fib)
                take_profit = entry_price - ((stop_loss - entry_price) * RR)
                entries = entry_price.tolist()
                stop_losses = stop_loss.tolist()
                take_profits = take_profit.tolist()
        plot_df = pd.DataFrame({"Occurence": occurences, "Entry": entries,
                                "Stop_Loss": stop_losses, "Take_Profit": take_profits})
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"])
        return plot_df

    def TripleTop(self, RR):
        sp = self._sp
        min_range = sp["min_range_ratio"]
        sl_fib = sp["sl_fib"]
        conditions = (
            self.new_df['low_shift_0'].notna() &
            self.new_df['low_shift_2'].notna() &
            self.new_df['low_shift_4'].notna() &
            self.new_df['high_shift_1'].notna() &
            self.new_df['high_shift_3'].notna() &
            (self.new_df['low_shift_0'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_2'] < self.new_df['high_shift_1']) &
            (self.new_df['high_shift_3'] > self.new_df['low_shift_2']) &
            (self.new_df['low_shift_0'] < self.new_df['low_shift_2']) &
            (self.new_df['high_shift_3'] < self.new_df['high_shift_1']) &
            (self.new_df['low_shift_4'] < self.new_df['low_shift_2']) &
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (min_range * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )
        new_df_filtered = self.new_df[conditions]
        occurences, entries, stop_losses, take_profits = [], [], [], []
        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_2']
            entry_price = new_df_filtered['low_shift_2'] - block_range
            stop_loss = new_df_filtered['high_shift_1'] + (block_range * sl_fib)
            take_profit = entry_price - ((stop_loss - entry_price) * RR)
            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()
        plot_df = pd.DataFrame({"Occurence": occurences, "Entry": entries,
                                "Stop_Loss": stop_losses, "Take_Profit": take_profits})
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"]
        )
        return plot_df

    def Structure2(self, RR):
        sl_fib = float(self._sp.get("sl_fib", 0.272))
        min_expansion_ratio = float(self._sp.get("min_expansion_ratio", 0.10))
        ob_retrace_level = float(self._sp.get("ob_retrace_level", 1.0))

        # Previous swing range and breakout expansion
        bull_prev_range = self.new_df['high_shift_2'] - self.new_df['low_shift_1']
        bull_expansion = self.new_df['high_shift_0'] - self.new_df['high_shift_2']

        bull_conditions = (
            self.new_df['high_shift_0'].notna() &
            self.new_df['low_shift_1'].notna() &
            self.new_df['high_shift_2'].notna() &
            (self.new_df['high_shift_0'] > self.new_df['high_shift_2']) &
            (self.new_df['high_shift_0'] > self.new_df['low_shift_1']) &
            (self.new_df['low_shift_1'] < self.new_df['high_shift_2']) &
            (bull_prev_range > 0) &
            (bull_expansion >= (bull_prev_range * min_expansion_ratio))
        )

        bear_prev_range = self.new_df['high_shift_1'] - self.new_df['low_shift_2']
        bear_expansion = self.new_df['low_shift_2'] - self.new_df['low_shift_0']

        bear_conditions = (
            self.new_df['low_shift_0'].notna() &
            self.new_df['high_shift_1'].notna() &
            self.new_df['low_shift_2'].notna() &
            (self.new_df['low_shift_0'] < self.new_df['low_shift_2']) &
            (self.new_df['low_shift_0'] < self.new_df['high_shift_1']) &
            (self.new_df['high_shift_1'] > self.new_df['low_shift_2']) &
            (bear_prev_range > 0) &
            (bear_expansion >= (bear_prev_range * min_expansion_ratio))
        )

        trades = []
        bull_df = self.new_df[bull_conditions]
        if not bull_df.empty:
            bull_occ = bull_df.index.tolist()
            bull_h0 = bull_df['high_shift_0'].tolist()
            bull_l1 = bull_df['low_shift_1'].tolist()
            for occ, h0, l1 in zip(bull_occ, bull_h0, bull_l1):
                block_range = h0 - l1
                if block_range <= 0:
                    continue
                entry = h0 - (block_range * ob_retrace_level)
                sl = l1 - (block_range * sl_fib)
                if entry <= sl:
                    continue
                tp = entry + ((entry - sl) * RR)
                trades.append({
                    "Occurence": occ, "Entry": entry, "Stop_Loss": sl,
                    "Take_Profit": tp, "Risk_to_Reward_Ratio": RR
                })

        bear_df = self.new_df[bear_conditions]
        if not bear_df.empty:
            bear_occ = bear_df.index.tolist()
            bear_h1 = bear_df['high_shift_1'].tolist()
            bear_l0 = bear_df['low_shift_0'].tolist()
            for occ, h1, l0 in zip(bear_occ, bear_h1, bear_l0):
                block_range = h1 - l0
                if block_range <= 0:
                    continue
                entry = l0 + (block_range * ob_retrace_level)
                sl = h1 + (block_range * sl_fib)
                if sl <= entry:
                    continue
                tp = entry - ((sl - entry) * RR)
                trades.append({
                    "Occurence": occ, "Entry": entry, "Stop_Loss": sl,
                    "Take_Profit": tp, "Risk_to_Reward_Ratio": RR
                })

        if trades:
            plot_df = pd.DataFrame(trades)
            plot_df.sort_values("Occurence", inplace=True)
            plot_df.reset_index(drop=True, inplace=True)
        else:
            plot_df = pd.DataFrame(columns=["Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio"])

        return plot_df

    def Structure2_MTF(self, RR):
        return self.Structure2(RR)

    def LuxAlgoSMC(self, RR):
        """LuxAlgo SMC port - same engine as the main Strategy class."""
        from . import luxalgo_smc
        from .smc_core import pip_size

        p = {**luxalgo_smc.DEFAULT_PARAMS, **self._sp}
        pip = pip_size(self.symbol, self.dataframe)
        trades = luxalgo_smc.find_luxalgo_smc(self.dataframe, pip, RR, p)
        return luxalgo_smc.trades_to_plot_df(trades)

    def ChochPullbackRetest(self, RR):
        """CHoCH pullback-retest strategy."""
        from .choch_pullback_retest import find_signals
        trades = find_signals(self.dataframe, sl_anchor="prev", **self._sp)
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio"]
        if not len(trades):
            return pd.DataFrame(columns=cols)
        out = trades.copy()
        if RR is not None and float(RR) > 0:
            rr_val = float(RR)
            risk = (out["Entry"] - out["Stop_Loss"]).abs()
            is_buy = out["Direction"].str.upper() == "BUY"
            out["Take_Profit"] = np.where(
                is_buy,
                out["Entry"] + risk * rr_val,
                out["Entry"] - risk * rr_val,
            )
            out["Risk_to_Reward_Ratio"] = rr_val
        out = out.rename(columns={"EntryTime": "Occurence"})
        return out[cols].reset_index(drop=True)

    def ChochScalper(self, RR):
        """Fast causal Change of Character (CHoCH) scalper."""
        from .choch_scalper import find_signals
        trades = find_signals(self.dataframe, rr=RR, **self._sp)
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio"]
        if trades.empty:
            return pd.DataFrame(columns=cols)
        return trades[cols].reset_index(drop=True)

    def MTF_TrendBreakout(self, RR):
        """Multi-Timeframe Trend Breakout strategy."""
        from .mtf_trend_breakout import find_signals
        trades = find_signals(self.dataframe, rr=RR, symbol=self.symbol, **self._sp)
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio"]
        if trades.empty:
            return pd.DataFrame(columns=cols)
        return trades[cols].reset_index(drop=True)

STRATEGIES = ["Noir", "BreakerBlock", "DoubleTop", "TripleTop", "Structure2", "Structure2_MTF", "LuxAlgoSMC", "ChochPullbackRetest", "ChochScalper", "MTF_TrendBreakout"]
# Snapshot of the original built-ins; custom strategies get appended to
# STRATEGIES at runtime by custom_strategies.engine.register_with_optimizer().
BUILTIN_STRATEGIES = list(STRATEGIES)
STRAT_IDX = {s: i for i, s in enumerate(STRATEGIES)}
STRATEGY_PARAM_KEYS = {s: list(STRATEGY_PARAM_BOUNDS[s].keys()) for s in STRATEGIES}
STRATEGY_PARAM_NDIMS = {s: len(STRATEGY_PARAM_KEYS[s]) for s in STRATEGIES}

POLY_MIN, POLY_MAX = 2, 14
WIN_MIN, WIN_MAX = 3, 19
ORDER_MIN, ORDER_MAX = 2, 14
TREND_WING_MIN, TREND_WING_MAX = 0, 20


def _trend_filter_label(trend_wing):
    if trend_wing is None or int(trend_wing) <= 0:
        return "off"
    return f"ms_wing{int(trend_wing)}"


def _parse_trend_wing(trend_filter):
    tf = (trend_filter or "off").strip().lower()
    if tf.startswith("ms_wing"):
        try:
            val = int(tf.replace("ms_wing", ""))
            return max(1, val)
        except ValueError:
            return 2
    return 0

DEFAULT_RR = 5.0
DEFAULT_RISK_AMOUNT = 25.0
DEFAULT_RISK_TYPE = "fixed"
DEFAULT_INITIAL_BALANCE = 1000.0
DEFAULT_MIN_TRADES = 10

TF_MAP = {
    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M10": mt5.TIMEFRAME_M10,
    "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1,
}


def _slice_ohlcv_range(ohlcv, start, end):
    """Slice an OHLCV DataFrame indexed by naive timestamps to [start, end]."""
    from currency.unified_trading import _normalize_range
    s_ts, e_ts = _normalize_range(start, end)
    if ohlcv.index.tz is not None:
        ohlcv = ohlcv.copy()
        ohlcv.index = ohlcv.index.tz_convert(None)
    ohlcv = ohlcv.sort_index()
    if s_ts is not None:
        ohlcv = ohlcv[ohlcv.index >= s_ts]
    if e_ts is not None:
        ohlcv = ohlcv[ohlcv.index <= e_ts]
    return ohlcv


def _read_csv_ohlcv(csv_path):
    df = pd.read_csv(csv_path)
    col_map = {col.lower(): col for col in df.columns}
    time_col = col_map.get("time", "time")
    df["time"] = pd.to_datetime(df[time_col])
    df.set_index("time", inplace=True)

    rename_map = {
        col_map.get("open", "open"): "Open",
        col_map.get("high", "high"): "High",
        col_map.get("low", "low"): "Low",
        col_map.get("close", "close"): "Close",
        col_map.get("tick_volume", col_map.get("volume", "tick_volume")): "Volume"
    }
    df.rename(columns=rename_map, inplace=True)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if "spread" in df.columns:
        cols.append("spread")
    ohlcv = df[cols].copy()
    if "spread" not in ohlcv.columns:
        ohlcv["spread"] = 0.0
    return ohlcv


def _fetch_data(symbol, timeframe_name, start, end, prefer_local=True):
    from currency.unified_trading import _csv_covers_range, _normalize_range, _merge_and_save_csv

    csv_path = os.path.join(HISTORY_DATA_DIR, f"{symbol}_data_{timeframe_name}.csv")
    s_ts, e_ts = _normalize_range(start, end)

    # 1. Primary: Use local CSV ONLY if it covers the requested [start, end] date range
    if prefer_local and os.path.exists(csv_path) and os.path.getsize(csv_path) > 64:
        try:
            covers, _, _ = _csv_covers_range(csv_path, s_ts, e_ts)
            if covers:
                ohlcv = _read_csv_ohlcv(csv_path)
                return _slice_ohlcv_range(ohlcv, s_ts, e_ts)
        except Exception:
            pass

    # 2. Fetch from MetaTrader 5 when CSV is missing or doesn't cover requested dates
    rates = None
    try:
        if hasattr(mt5, "copy_rates_range") and timeframe_name in TF_MAP:
            fetch_start = s_ts.to_pydatetime() if s_ts is not None else start
            fetch_end = e_ts.to_pydatetime() if e_ts is not None else end
            rates = mt5.copy_rates_range(symbol, TF_MAP[timeframe_name], fetch_start, fetch_end)
            if (rates is None or len(rates) == 0) and hasattr(mt5, "copy_rates_from_pos"):
                rates = mt5.copy_rates_from_pos(symbol, TF_MAP[timeframe_name], 0, 50000)
    except Exception:
        pass
    if rates is not None and len(rates) > 0:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        rename_map = {
            "open": "Open", "high": "High", "low": "Low", "close": "Close",
        }
        if "tick_volume" in df.columns:
            rename_map["tick_volume"] = "Volume"
        elif "real_volume" in df.columns:
            rename_map["real_volume"] = "Volume"
        df.rename(columns=rename_map, inplace=True)
        # Merge & cache to local CSV
        try:
            _merge_and_save_csv(csv_path, df)
        except Exception:
            pass
        df.set_index("time", inplace=True)
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if "spread" in df.columns:
            cols.append("spread")
        ohlcv = df[cols].copy()
        if "spread" not in ohlcv.columns:
            ohlcv["spread"] = 0.0
        return _slice_ohlcv_range(ohlcv, s_ts, e_ts)

    # 3. Last resort fallback to existing CSV
    if os.path.exists(csv_path):
        try:
            ohlcv = _read_csv_ohlcv(csv_path)
            return _slice_ohlcv_range(ohlcv, s_ts, e_ts)
        except Exception:
            pass

    return None


def _clean_and_detect(df, polyorder, window_length, order):
    close_prices = df["Close"].to_numpy(dtype=float)
    smoothed = savgol_filter(close_prices, window_length, polyorder)
    df["smoothed_close"] = smoothed
    # Causal confirmation delay: see detect_pivot_points in unified_trading.
    lag = int(order) + int(window_length) // 2
    highs = argrelextrema(smoothed, np.greater, mode="clip", order=order)[0]
    lows = argrelextrema(smoothed, np.less, mode="clip", order=order)[0]
    n = len(df)
    high_np = df["High"].to_numpy(dtype=float)
    low_np = df["Low"].to_numpy(dtype=float)
    for src, col, price_np in ((highs, "Is_High", high_np), (lows, "Is_Low", low_np)):
        arr = np.full(n, np.nan, dtype=float)
        if len(src):
            valid = src[src + lag < n]
            if len(valid):
                arr[valid + lag] = price_np[valid]
        df[col] = arr


def _run_backtest(df, plot_df, rr, initial_balance, risk_amount,
                  point_size, min_stop_dist, spread_arr, max_pending_bars=96,
                  structure_trend=None, market_entry=False, allow_tight_sl=False,
                  consolidation_mask=None, return_dd=False):
    if plot_df.empty:
        return (0, 0, 0, initial_balance, 0.0) if return_dd else (0, 0, 0, initial_balance)

    high_arr = df["High"].to_numpy(dtype=float)
    low_arr = df["Low"].to_numpy(dtype=float)
    occ_locs = df.index.get_indexer(plot_df["Occurence"])
    entries = plot_df["Entry"].to_numpy(dtype=float)
    sls = plot_df["Stop_Loss"].to_numpy(dtype=float)
    tps = plot_df["Take_Profit"].to_numpy(dtype=float)

    from .fast_native import fast_simulate_backtest
    wins, losses, neither, balance, max_dd = fast_simulate_backtest(
        high_arr, low_arr, spread_arr,
        occ_locs, entries, sls, tps,
        initial_balance, risk_amount, min_stop_dist,
        max_pending_bars=max_pending_bars,
        structure_trend=structure_trend,
        consolidation_mask=consolidation_mask,
        market_entry=market_entry,
        allow_tight_sl=allow_tight_sl,
    )
    if return_dd:
        return wins, losses, neither, balance, max_dd
    return wins, losses, neither, balance


_custom_def_cache = {}


def _get_custom_def(strategy_name):
    """Return a custom strategy definition if strategy_name is user-defined."""
    if strategy_name in _custom_def_cache:
        return _custom_def_cache[strategy_name]
    try:
        from custom_strategies.engine import get_custom_strategy
        defn = get_custom_strategy(strategy_name)
    except Exception:
        defn = None
    _custom_def_cache[strategy_name] = defn
    return defn


def _base_result(polyorder, window_length, order, strategy_name, strategy_params=None, trend_filter="off", htf_bias="off"):
    if strategy_params is None:
        strategy_params = {}
    return {
        "polyorder": polyorder, "window_length": window_length,
        "order": order, "strategy": strategy_name,
        "strategy_params": strategy_params.copy(),
        "trend_filter": trend_filter,
        "htf_bias": htf_bias,
        "wins": 0, "losses": 0, "neither": 0,
        "total_trades": 0, "final_balance": 0, "profit": 0,
        "win_rate": 0.0, "profit_factor": 0.0,
    }


def _score_from_stats(profit, max_dd, wins, losses, rr, risk_amount, fitness="profit"):
    fit = (fitness or "profit").strip().lower()
    if fit == "calmar":
        return profit / max(max_dd, risk_amount, 1.0)
    if fit == "profit_factor":
        pf = (wins * rr) / losses if losses > 0 else (wins * rr + 10.0)
        return pf if profit >= 0 else -abs(profit) / max(risk_amount, 1.0)
    return profit


_NON_SAVGOL_STRATEGIES = _NON_SAVGOL_STRATEGIES


def _evaluate(df, point_size, min_stop_dist, spread_arr,
              polyorder, window_length, order, strategy_name,
              rr, risk_amount, initial_balance, min_trades,
              strategy_params=None, symbol=None,
              trend_filter="off", structure_trend=None,
              allow_tight_sl=None, consolidation_mask=None,
              fitness="profit", pivot_cache=None, htf_bias="off"):
    if strategy_params is None:
        strategy_params = {}
    br = _base_result(polyorder, window_length, order, strategy_name, strategy_params, trend_filter=trend_filter, htf_bias=htf_bias)

    if strategy_name not in _NON_SAVGOL_STRATEGIES:
        pkey = (int(polyorder), int(window_length), int(order))
        if pivot_cache is not None and pkey in pivot_cache:
            df["Is_High"], df["Is_Low"] = pivot_cache[pkey]
        else:
            _clean_and_detect(df, polyorder, window_length, order)
            if pivot_cache is not None:
                pivot_cache[pkey] = (df["Is_High"].to_numpy(copy=True), df["Is_Low"].to_numpy(copy=True))

    custom_def = _get_custom_def(strategy_name)
    if custom_def is not None:
        from custom_strategies.engine import generate_signals
        plot_df = generate_signals(custom_def, df, rr=rr, params=strategy_params)
    else:
        strategy = ParameterizedStrategy(df, strategy_params, symbol=symbol)
        plot_df = getattr(strategy, strategy_name)(RR=rr)
    if plot_df.empty:
        return -1e9, {**br, "score": -1e9, "error": "no trade signals"}

    use_tight = ("scalp" in strategy_name.lower()) if allow_tight_sl is None else bool(allow_tight_sl)
    wins, losses, neither, final_balance, max_dd = _run_backtest(
        df, plot_df, rr, initial_balance, risk_amount,
        point_size=point_size, min_stop_dist=min_stop_dist, spread_arr=spread_arr,
        structure_trend=structure_trend,
        market_entry=_is_market_entry_strategy(strategy_name),
        allow_tight_sl=use_tight,
        consolidation_mask=consolidation_mask,
        return_dd=True,
    )

    total_trades = wins + losses
    if total_trades < min_trades:
        return -1e6 + total_trades, {
            **br, "score": -1e6 + total_trades, "wins": wins, "losses": losses,
            "total_trades": total_trades,
            "error": f"only {total_trades} trades (<{min_trades})",
        }

    profit = final_balance - initial_balance
    win_rate = wins / total_trades
    profit_factor = (wins * rr) / losses if losses > 0 else float("inf")
    score = _score_from_stats(profit, max_dd, wins, losses, rr, risk_amount, fitness=fitness)
    details = {
        **br, "score": round(score, 4),
        "wins": wins, "losses": losses, "neither": neither,
        "total_trades": total_trades,
        "final_balance": round(final_balance, 2),
        "profit": round(profit, 2),
        "max_drawdown": round(max_dd, 2),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4) if profit_factor != float("inf") else "inf",
    }
    return score, details


HTF_BIAS_CHOICES = [
    "off",
    "M15_wing2", "M15_wing3",
    "M30_wing2", "M30_wing3",
    "H1_wing2", "H1_wing3",
    "H4_wing2", "H4_wing3",
    "D1_wing2",
]


def _strat_ndims(strategies, optimize_trend=False, optimize_htf=False):
    base = 3 + STRATEGY_PARAM_NDIMS[strategies[0]] if len(strategies) == 1 else 4
    return base + (1 if optimize_trend else 0) + (1 if optimize_htf else 0)


def _strat_param_keys(strategies):
    if len(strategies) == 1:
        return STRATEGY_PARAM_KEYS[strategies[0]]
    return []


def _param_defaults_from_norm(strategies, x_norm):
    if len(strategies) == 1:
        s = strategies[0]
        keys = STRATEGY_PARAM_KEYS[s]
        bounds = STRATEGY_PARAM_BOUNDS[s]
        return {k: x_norm[3 + i] * (bounds[k][1] - bounds[k][0]) + bounds[k][0]
                for i, k in enumerate(keys)}
    return {}


def _encode_params(polyorder, window_length, order, strategy_name_or_params,
                   strategies=None, strategy_params=None,
                   optimize_trend=False, trend_wing=0,
                   trend_bounds=(TREND_WING_MIN, TREND_WING_MAX),
                   optimize_htf=False, htf_bias="off"):
    if strategies is None:
        strategies = STRATEGIES
    dims = _strat_ndims(strategies, optimize_trend=optimize_trend, optimize_htf=optimize_htf)
    arr = np.zeros(dims)
    arr[0] = (polyorder - POLY_MIN) / (POLY_MAX - POLY_MIN)
    arr[1] = (window_length - WIN_MIN) / (WIN_MAX - WIN_MIN)
    arr[2] = (order - ORDER_MIN) / (ORDER_MAX - ORDER_MIN)
    if len(strategies) == 1:
        s = strategies[0]
        if strategy_params is None:
            strategy_params = {}
        bounds = STRATEGY_PARAM_BOUNDS[s]
        keys = STRATEGY_PARAM_KEYS[s]
        for i, k in enumerate(keys):
            val = strategy_params.get(k, STRATEGY_PARAM_DEFAULTS[s][k])
            arr[3 + i] = (val - bounds[k][0]) / (bounds[k][1] - bounds[k][0])
        tail = 3 + len(keys)
    else:
        n_strat = len(strategies)
        idx = strategies.index(strategy_name_or_params) if strategy_name_or_params in strategies else 0
        arr[3] = idx / (n_strat - 1) if n_strat > 1 else 0.5
        tail = 4
    if optimize_trend:
        t_lo, t_hi = trend_bounds
        span = max(t_hi - t_lo, 1)
        arr[tail] = np.clip((trend_wing - t_lo) / span, 0.0, 1.0)
        tail += 1
    if optimize_htf:
        h_idx = HTF_BIAS_CHOICES.index(htf_bias) if htf_bias in HTF_BIAS_CHOICES else 0
        arr[tail] = h_idx / max(len(HTF_BIAS_CHOICES) - 1, 1)
    return arr


def _decode_params(x_norm, strategies=None, optimize_trend=False,
                   trend_bounds=(TREND_WING_MIN, TREND_WING_MAX),
                   optimize_htf=False):
    if strategies is None:
        strategies = STRATEGIES
    polyorder = int(round(x_norm[0] * (POLY_MAX - POLY_MIN) + POLY_MIN))
    window_length = int(round(x_norm[1] * (WIN_MAX - WIN_MIN) + WIN_MIN))
    order = int(round(x_norm[2] * (ORDER_MAX - ORDER_MIN) + ORDER_MIN))
    tail = 3 + STRATEGY_PARAM_NDIMS[strategies[0]] if len(strategies) == 1 else 4
    trend_wing = 0
    if optimize_trend:
        t_lo, t_hi = trend_bounds
        trend_wing = int(round(x_norm[tail] * (t_hi - t_lo) + t_lo))
        trend_wing = int(np.clip(trend_wing, t_lo, t_hi))
        tail += 1
    htf_bias = "off"
    if optimize_htf:
        h_idx = int(round(x_norm[tail] * (len(HTF_BIAS_CHOICES) - 1)))
        h_idx = int(np.clip(h_idx, 0, len(HTF_BIAS_CHOICES) - 1))
        htf_bias = HTF_BIAS_CHOICES[h_idx]
    if len(strategies) == 1:
        s = strategies[0]
        strategy_params = _param_defaults_from_norm(strategies, x_norm)
        return polyorder, window_length, order, s, strategy_params, trend_wing, htf_bias
    n_strat = len(strategies)
    strat_idx = int(round(x_norm[3] * (n_strat - 1))) if n_strat > 1 else 0
    strategy_name = strategies[min(strat_idx, n_strat - 1)]
    return polyorder, window_length, order, strategy_name, {}, trend_wing, htf_bias


def _sobol_samples(n, strategies=None, seed=42, optimize_trend=False,
                   trend_bounds=(TREND_WING_MIN, TREND_WING_MAX), optimize_htf=False):
    dims = _strat_ndims(strategies, optimize_trend=optimize_trend, optimize_htf=optimize_htf)
    pow2 = 2 ** int(np.floor(np.log2(n)))
    sampler = qmc.Sobol(d=dims, seed=seed)
    all_samples = []
    if pow2 >= 2:
        all_samples.extend(sampler.random(pow2))
    remaining = n - len(all_samples)
    if remaining > 0:
        rng = np.random.RandomState(seed + 1)
        all_samples.extend(rng.uniform(size=(remaining, dims)))
    return [_decode_params(s, strategies, optimize_trend=optimize_trend, trend_bounds=trend_bounds, optimize_htf=optimize_htf)
            for s in all_samples]


def _random_candidates(n, rng, strategies=None, optimize_trend=False,
                       trend_bounds=(TREND_WING_MIN, TREND_WING_MAX), optimize_htf=False):
    if strategies is None:
        strategies = STRATEGIES
    candidates = []
    keys = _strat_param_keys(strategies)
    bounds_dict = STRATEGY_PARAM_BOUNDS.get(strategies[0], {}) if len(strategies) == 1 else {}
    t_lo, t_hi = trend_bounds
    for _ in range(n):
        polyorder = rng.randint(POLY_MIN, POLY_MAX + 1)
        window_length = rng.randint(WIN_MIN, WIN_MAX + 1)
        order = rng.randint(ORDER_MIN, ORDER_MAX + 1)
        window_length = max(window_length, polyorder + 2)
        if window_length % 2 == 0:
            window_length += 1
        window_length = min(window_length, WIN_MAX)
        strategy_params = {}
        for k in keys:
            lo, hi = bounds_dict[k]
            strategy_params[k] = rng.uniform(lo, hi)
        trend_wing = int(rng.randint(t_lo, t_hi + 1)) if optimize_trend else 0
        htf_bias = str(rng.choice(HTF_BIAS_CHOICES)) if optimize_htf else "off"
        if len(strategies) == 1:
            candidates.append((polyorder, window_length, order, strategies[0], strategy_params, trend_wing, htf_bias))
        else:
            strategy_name = rng.choice(strategies)
            candidates.append((polyorder, window_length, order, strategy_name, strategy_params, trend_wing, htf_bias))
    return candidates


def optimize(symbol, timeframe="M10", start_str=None, end_str=None,
             n_iterations=80, n_initial=20, rr=DEFAULT_RR,
             risk_amount=DEFAULT_RISK_AMOUNT, risk_type=DEFAULT_RISK_TYPE,
             initial_balance=DEFAULT_INITIAL_BALANCE, min_trades=DEFAULT_MIN_TRADES,
             strategies=None, progress_callback=None, stop_check=None,
             trend_filter="off", optimize_trend=False,
             trend_wing_min=TREND_WING_MIN, trend_wing_max=TREND_WING_MAX,
             allow_tight_sl="auto", spread_points=None,
             consolidation_filter="off",
             htf_bias="off", optimize_htf=False,
             method="bayesian", pop_size=40, generations=25,
             mutation_rate=0.18, fitness="profit"):
    mt5_ok = False
    try:
        mt5_ok = mt5.initialize()
    except Exception:
        pass

    try:
        if start_str is None:
            start = datetime.now() - timedelta(days=180)
        else:
            start = datetime.strptime(start_str, "%Y-%m-%d")
        if end_str is None:
            end = datetime.now()
        else:
            end = datetime.strptime(end_str, "%Y-%m-%d")

        if strategies is None:
            strategies = STRATEGIES
        strat_list = list(strategies)

        t_lo = max(0, min(100, int(trend_wing_min)))
        t_hi = max(t_lo, min(100, int(trend_wing_max)))
        trend_bounds = (t_lo, t_hi)
        fixed_trend_wing = _parse_trend_wing(trend_filter)

        # Make user-created strategies (web Strategy Lab) optimizable
        try:
            from custom_strategies.engine import register_with_optimizer
            register_with_optimizer()
            _custom_def_cache.clear()
        except Exception:
            pass

        def _report(msg):
            if progress_callback:
                progress_callback(msg)

        if not mt5_ok:
            _report("[INFO] MT5 not connected. Using local historical datasets for optimization...")

        _report(f"[OPTIMIZE] {symbol} {timeframe} | {start.date()} -> {end.date()}")
        _report(f"[OPTIMIZE] Strategies: {', '.join(strat_list)}")
        trend_desc = f" trend_wing=[{t_lo},{t_hi}] (0=off)" if optimize_trend else f" trend_filter={_trend_filter_label(fixed_trend_wing)}"
        _report(f"[OPTIMIZE] Search space: polyorder=[{POLY_MIN},{POLY_MAX}] "
                f"window_length=[{WIN_MIN},{WIN_MAX}] order=[{ORDER_MIN},{ORDER_MAX}]{trend_desc}")
        _report("")

        _report("[FETCH] Loading historical data...")
        raw_df = _fetch_data(symbol, timeframe, start, end)
        if raw_df is None or len(raw_df) < 50:
            _report(f"[ERROR] Insufficient data for {symbol} ({len(raw_df) if raw_df is not None else 0} rows)")
            return None, []

        from .strategy_utils import infer_point_size
        point_size = infer_point_size(symbol, sample_price=float(raw_df["Low"].iloc[0]) if len(raw_df) else None)
        min_stop_dist = 0.0
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is not None:
                point_size = symbol_info.point
                min_stop_dist = symbol_info.trade_stops_level * point_size
        except Exception:
            pass

        raw_spreads = raw_df["spread"].to_numpy(dtype=float) if "spread" in raw_df.columns else np.zeros(len(raw_df), dtype=float)
        if spread_points is not None:
            try:
                sp_override = max(0.0, float(spread_points)) * point_size
                spread_arr = np.full(len(raw_df), sp_override, dtype=float)
            except (TypeError, ValueError):
                spread_arr = raw_spreads * point_size
        else:
            spread_arr = raw_spreads * point_size
            if len(spread_arr) > 0 and not np.any(spread_arr > 0):
                from currency.unified_trading import get_symbol_spread_price
                live_sp = get_symbol_spread_price(symbol, point_size=point_size)
                if live_sp > 0:
                    spread_arr = np.full(len(raw_df), live_sp, dtype=float)

        tight_sl_mode = str(allow_tight_sl or "auto").strip().lower()
        tight_sl_flag = True if tight_sl_mode in ("true", "1", "yes", "always", "on") else (
            False if tight_sl_mode in ("false", "0", "no", "strict", "off") else None
        )

        # Cache causal structure trend arrays per wing value, HTF bias arrays per spec, and Savitzky-Golay pivots per (P, W, O)
        trend_cache = {}
        htf_cache = {}
        pivot_cache = {}
        from currency.unified_trading import (
            _parse_consolidation_filter,
            _parse_htf_bias,
            _compute_htf_bias,
            combine_trend_filters,
        )
        from .fast_native import (
            get_backend_name,
            fast_structure_trend,
            fast_consolidation_mask,
            fast_eval_choch_batch,
        )

        open_np = raw_df["Open"].to_numpy(dtype=float)
        high_np = raw_df["High"].to_numpy(dtype=float)
        low_np = raw_df["Low"].to_numpy(dtype=float)
        close_np = raw_df["Close"].to_numpy(dtype=float)

        consolidation_mask = None
        cons_parsed = _parse_consolidation_filter(consolidation_filter)
        if cons_parsed is not None:
            consolidation_mask = fast_consolidation_mask(
                high_np, low_np, close_np, period=cons_parsed[0], max_chop=cons_parsed[1]
            )

        fixed_htf_bias = str(htf_bias or "off").strip()

        def _get_structure_trend(wing_val):
            w = int(wing_val)
            if w <= 0:
                return None
            if w not in trend_cache:
                trend_cache[w] = fast_structure_trend(high_np, low_np, w)
            return trend_cache[w]

        def _get_htf_trend(htf_spec):
            parsed = _parse_htf_bias(htf_spec)
            if parsed is None:
                return None
            key = f"{parsed[0]}_wing{parsed[1]}"
            if key not in htf_cache:
                htf_cache[key] = _compute_htf_bias(raw_df, symbol, parsed[0], wing=parsed[1])
            return htf_cache[key]

        def _get_combined_trend(wing_val, htf_spec):
            ltf_t = _get_structure_trend(wing_val)
            htf_t = _get_htf_trend(htf_spec)
            return combine_trend_filters(ltf_t, htf_t)

        method_clean = (method or "bayesian").strip().lower()
        fitness_clean = (fitness or "profit").strip().lower()
        backend_name = get_backend_name()

        _report(f"[FETCH] Loaded {len(raw_df)} candles for {symbol}, "
                f"point_size={point_size}, min_stop_dist={min_stop_dist:.5f}, engine={backend_name}")

        scores = []
        X = []
        history = []

        if method_clean == "genetic":
            import time as _time
            t0 = _time.perf_counter()
            pop_n = max(8, min(500, int(pop_size)))
            gen_n = max(2, min(500, int(generations)))
            mut_r = max(0.02, min(0.8, float(mutation_rate)))
            elite_k = max(2, min(6, pop_n // 10))
            dims = _strat_ndims(strat_list, optimize_trend=optimize_trend, optimize_htf=optimize_htf)

            use_native_choch = (
                len(strat_list) == 1
                and strat_list[0] in ("ChochScalper", "ChochPullbackRetest")
                and (not optimize_htf)
                and (_parse_htf_bias(fixed_htf_bias) is None)
            )
            mode_tag = "NATIVE MULTI-CORE LLVM BATCH" if use_native_choch else f"{backend_name} accelerated"
            htf_desc = "optimize" if optimize_htf else fixed_htf_bias
            _report(
                f"[GA] Genetic Optimization ({mode_tag}) | pop={pop_n} × gen={gen_n} "
                f"({pop_n * gen_n} evals) | mut={mut_r:.2f} | fitness={fitness_clean} | htf={htf_desc}"
            )
            _report("")

            rng = np.random.RandomState(42)
            # Sobol-seeded initial population in [0, 1]^dims
            pow2 = 2 ** int(np.floor(np.log2(max(2, pop_n))))
            sampler = qmc.Sobol(d=dims, seed=42)
            pop_init = list(sampler.random(pow2)) if pow2 >= 2 else []
            if len(pop_init) < pop_n:
                pop_init.extend(rng.uniform(size=(pop_n - len(pop_init), dims)))
            pop = np.clip(np.array(pop_init[:pop_n], dtype=float), 0.0, 1.0)

            eval_cache = {}
            best_overall = None
            best_overall_score = -1e18
            total_evals = 0

            for gen in range(gen_n):
                if stop_check and stop_check():
                    _report("[INFO] Optimization halted by user request.")
                    break

                decoded_list = []
                cache_keys = []
                to_eval_idx = []

                for idx_p in range(pop_n):
                    p_ord, w_len, o_val, s_name, s_params, t_wing, h_spec = _decode_params(
                        pop[idx_p], strat_list,
                        optimize_trend=optimize_trend, trend_bounds=trend_bounds,
                        optimize_htf=optimize_htf,
                    )
                    p_ord = int(np.clip(p_ord, POLY_MIN, POLY_MAX))
                    o_val = int(np.clip(o_val, ORDER_MIN, ORDER_MAX))
                    w_len = int(np.clip(w_len, WIN_MIN, WIN_MAX))
                    w_len = max(w_len, p_ord + 2)
                    if w_len % 2 == 0:
                        w_len += 1
                    w_len = min(w_len, WIN_MAX)
                    active_wing = int(t_wing) if optimize_trend else fixed_trend_wing
                    active_htf = h_spec if optimize_htf else fixed_htf_bias

                    sp_key = tuple((k, round(float(v), 4)) for k, v in sorted(s_params.items()))
                    ckey = (
                        (s_name, sp_key, active_wing, active_htf)
                        if s_name in _NON_SAVGOL_STRATEGIES
                        else (p_ord, w_len, o_val, s_name, sp_key, active_wing, active_htf)
                    )
                    decoded_list.append((p_ord, w_len, o_val, s_name, s_params, active_wing, active_htf))
                    cache_keys.append(ckey)
                    if ckey not in eval_cache:
                        to_eval_idx.append(idx_p)

                if to_eval_idx:
                    if use_native_choch:
                        s_name = strat_list[0]
                        is_scalp = (s_name == "ChochScalper")
                        use_tight = is_scalp if tight_sl_flag is None else bool(tight_sl_flag)
                        weak_lb = 120 if is_scalp else 300
                        pmat = np.empty((len(to_eval_idx), 7), dtype=np.float64)
                        for row_i, idx_p in enumerate(to_eval_idx):
                            _, _, _, _, s_params, active_wing, _ = decoded_list[idx_p]
                            pmat[row_i, 0] = s_params.get("wing", 2.0)
                            pmat[row_i, 1] = s_params.get("eqh_tol_atr", 1.2 if is_scalp else 1.0)
                            pmat[row_i, 2] = s_params.get("close_tol_frac", 0.20 if is_scalp else 0.15)
                            pmat[row_i, 3] = s_params.get("min_leg_atr", 0.30 if is_scalp else 0.50)
                            pmat[row_i, 4] = s_params.get("expiry_bars", 24.0 if is_scalp else 48.0)
                            pmat[row_i, 5] = s_params.get("sl_buffer_atr", 0.05 if is_scalp else 0.10)
                            pmat[row_i, 6] = float(active_wing)

                        res_mat = fast_eval_choch_batch(
                            open_np, high_np, low_np, close_np, spread_arr,
                            pmat, rr, initial_balance, risk_amount, min_stop_dist,
                            weak_lookback_bars=weak_lb, allow_tight_sl=use_tight,
                            consolidation_mask=consolidation_mask, trend_cache=trend_cache,
                        )
                        for row_i, idx_p in enumerate(to_eval_idx):
                            p_ord, w_len, o_val, s_name, s_params, active_wing, active_htf = decoded_list[idx_p]
                            w = int(res_mat[row_i, 0])
                            lo = int(res_mat[row_i, 1])
                            nei = int(res_mat[row_i, 2])
                            bal = float(res_mat[row_i, 3])
                            dd = float(res_mat[row_i, 4])
                            tot = w + lo
                            active_tf = _trend_filter_label(active_wing)
                            br = _base_result(p_ord, w_len, o_val, s_name, s_params, trend_filter=active_tf, htf_bias=active_htf)
                            if tot < min_trades:
                                sc = -1e6 + tot
                                det = {**br, "score": sc, "wins": w, "losses": lo, "neither": nei,
                                       "total_trades": tot, "final_balance": round(bal, 2),
                                       "profit": round(bal - initial_balance, 2), "max_drawdown": round(dd, 2)}
                            else:
                                prof = bal - initial_balance
                                wr = w / tot
                                pf = (w * rr) / lo if lo > 0 else float("inf")
                                sc = _score_from_stats(prof, dd, w, lo, rr, risk_amount, fitness=fitness_clean)
                                det = {
                                    **br, "score": round(sc, 4),
                                    "wins": w, "losses": lo, "neither": nei,
                                    "total_trades": tot, "final_balance": round(bal, 2),
                                    "profit": round(prof, 2), "max_drawdown": round(dd, 2),
                                    "win_rate": round(wr, 4),
                                    "profit_factor": round(pf, 4) if pf != float("inf") else "inf",
                                }
                            eval_cache[cache_keys[idx_p]] = (sc, det)
                            total_evals += 1
                    else:
                        for idx_p in to_eval_idx:
                            if stop_check and stop_check():
                                break
                            p_ord, w_len, o_val, s_name, s_params, active_wing, active_htf = decoded_list[idx_p]
                            active_tf = _trend_filter_label(active_wing)
                            active_trend_arr = _get_combined_trend(active_wing, active_htf)
                            sc, det = _evaluate(
                                raw_df, point_size, min_stop_dist, spread_arr,
                                p_ord, w_len, o_val, s_name,
                                rr, risk_amount, initial_balance, min_trades,
                                strategy_params=s_params, symbol=symbol,
                                trend_filter=active_tf, structure_trend=active_trend_arr,
                                allow_tight_sl=tight_sl_flag,
                                consolidation_mask=consolidation_mask,
                                fitness=fitness_clean,
                                pivot_cache=pivot_cache,
                                htf_bias=active_htf,
                            )
                            eval_cache[cache_keys[idx_p]] = (sc, det)
                            total_evals += 1

                gen_scores = np.empty(pop_n, dtype=float)
                gen_details = []
                for idx_p in range(pop_n):
                    sc, det = eval_cache.get(cache_keys[idx_p], (-1e9, {}))
                    gen_scores[idx_p] = sc
                    gen_details.append(det)

                order_idx = np.argsort(gen_scores)[::-1]
                best_g_idx = int(order_idx[0])
                best_g_score = float(gen_scores[best_g_idx])
                best_g_det = gen_details[best_g_idx]

                scores.append(best_g_score)
                history.append(best_g_det)
                if best_g_score > best_overall_score:
                    best_overall_score = best_g_score
                    best_overall = best_g_det

                sp_str = ""
                if best_g_det.get("strategy_params"):
                    sp_str = " " + " ".join(
                        f"{k}={v:.3f}" for k, v in sorted(best_g_det["strategy_params"].items())
                    )
                tf_g = best_g_det.get("trend_filter", "off")
                tf_str = f" TF={tf_g}" if (optimize_trend or tf_g != "off") else ""
                htf_g = best_g_det.get("htf_bias", "off")
                htf_str = f" HTF={htf_g}" if (optimize_htf or htf_g != "off") else ""
                pwo_str = (
                    f" P={best_g_det.get('polyorder')} W={best_g_det.get('window_length')} O={best_g_det.get('order')}"
                    if best_g_det.get("strategy") not in _NON_SAVGOL_STRATEGIES
                    else ""
                )
                elapsed = _time.perf_counter() - t0
                _report(
                    f"[GEN {gen+1:>2}/{gen_n}]{pwo_str} profit={best_g_det.get('profit', 0):>8} "
                    f"dd={best_g_det.get('max_drawdown', 0):>6} trades={best_g_det.get('total_trades', 0):>3} "
                    f"wr={best_g_det.get('win_rate', 0):>5} score={best_g_score:>7.2f}{tf_str}{htf_str}{sp_str} "
                    f"({elapsed:.2f}s)"
                )

                if gen + 1 < gen_n:
                    # Elitism + Tournament Selection + BLX-alpha Crossover + Adaptive Mutation
                    next_pop = np.empty_like(pop)
                    for e in range(elite_k):
                        next_pop[e] = pop[order_idx[e]]

                    # Decay mutation sigma smoothly across generations
                    sigma = 0.22 * (1.0 - 0.65 * (gen / max(1, gen_n - 1)))
                    for child_i in range(elite_k, pop_n):
                        # Tournament selection (k=3) for two parents
                        t1 = rng.randint(0, pop_n, size=3)
                        p1 = pop[t1[int(np.argmax(gen_scores[t1]))]]
                        t2 = rng.randint(0, pop_n, size=3)
                        p2 = pop[t2[int(np.argmax(gen_scores[t2]))]]

                        # BLX-alpha (0.25) crossover
                        alpha = 0.25
                        lo_c = np.minimum(p1, p2)
                        hi_c = np.maximum(p1, p2)
                        span = hi_c - lo_c
                        child = rng.uniform(lo_c - alpha * span, hi_c + alpha * span)

                        # Gene-wise Gaussian mutation
                        mut_mask = rng.uniform(size=dims) < mut_r
                        if mut_mask.any():
                            child[mut_mask] += rng.normal(0.0, sigma, size=int(mut_mask.sum()))
                        next_pop[child_i] = np.clip(child, 0.0, 1.0)
                    pop = next_pop

            elapsed = _time.perf_counter() - t0
            rate = total_evals / max(elapsed, 1e-6)
            _report(f"[GA] Completed {total_evals} unique evaluations in {elapsed:.2f}s ({rate:.0f} evals/sec)")
            if not history:
                return None, []
        else:
            _report(f"[OPTIMIZE] Initial {n_initial} Sobol samples + {n_iterations - n_initial} Bayesian iterations")
            _report("")

            n_init = min(n_initial, n_iterations)
            initial_params = _sobol_samples(
                n_init, strat_list,
                optimize_trend=optimize_trend, trend_bounds=trend_bounds,
                optimize_htf=optimize_htf,
            )
            rng = np.random.RandomState(42)

            for step in range(n_iterations):
                if stop_check and stop_check():
                    _report("[INFO] Optimization halted by user request.")
                    break
                if step < n_init:
                    polyorder, window_length, order, strategy_name, strategy_params, trend_wing, htf_spec = initial_params[step]
                else:
                    X_arr = np.array(X)
                    y_arr = np.array(scores)
                    y_std = y_arr.std()
                    if y_std < 1e-6:
                        y_std = 1.0

                    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                              * Matern(length_scale=1.0, nu=2.5)
                              + WhiteKernel(noise_level=0.1 * y_std, noise_level_bounds=(1e-6, 1.0)))
                    surrogate = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2,
                                                          random_state=42, normalize_y=True)
                    surrogate.fit(X_arr, y_arr)

                    candidates = _random_candidates(
                        500, rng, strat_list,
                        optimize_trend=optimize_trend, trend_bounds=trend_bounds,
                        optimize_htf=optimize_htf,
                    )
                    X_candidates = np.array([_encode_params(*c[:3], c[3], strat_list,
                                            strategy_params=c[4] if len(c) > 4 else None,
                                            optimize_trend=optimize_trend,
                                            trend_wing=c[5] if len(c) > 5 else 0,
                                            trend_bounds=trend_bounds,
                                            optimize_htf=optimize_htf,
                                            htf_bias=c[6] if len(c) > 6 else "off")
                                            for c in candidates])
                    preds, stds = surrogate.predict(X_candidates, return_std=True)
                    y_best = y_arr.max()

                    with np.errstate(divide="ignore", invalid="ignore"):
                        imp = preds - y_best
                        Z = imp / stds
                        ei = imp * _norm_cdf(Z) + stds * _norm_pdf(Z)
                        ei[stds <= 1e-8] = 0.0

                    best_idx = np.argmax(ei)
                    if ei.max() <= 0:
                        best_idx = np.argmax(stds)
                    polyorder, window_length, order, strategy_name, strategy_params, trend_wing, htf_spec = candidates[best_idx]

                active_wing = int(trend_wing) if optimize_trend else fixed_trend_wing
                active_tf = _trend_filter_label(active_wing)
                active_htf = htf_spec if optimize_htf else fixed_htf_bias
                active_trend_arr = _get_combined_trend(active_wing, active_htf)

                polyorder = np.clip(polyorder, POLY_MIN, POLY_MAX)
                order = np.clip(order, ORDER_MIN, ORDER_MAX)
                window_length = np.clip(window_length, WIN_MIN, WIN_MAX)
                window_length = max(window_length, polyorder + 2)
                if window_length % 2 == 0:
                    window_length += 1
                window_length = min(window_length, WIN_MAX)

                score, details = _evaluate(
                    raw_df, point_size, min_stop_dist, spread_arr,
                    int(polyorder), int(window_length), int(order), strategy_name,
                    rr, risk_amount, initial_balance, min_trades,
                    strategy_params=strategy_params, symbol=symbol,
                    trend_filter=active_tf, structure_trend=active_trend_arr,
                    allow_tight_sl=tight_sl_flag,
                    consolidation_mask=consolidation_mask,
                    fitness=fitness_clean,
                    pivot_cache=pivot_cache,
                    htf_bias=active_htf,
                )

                X.append(_encode_params(int(polyorder), int(window_length), int(order), strategy_name, strat_list,
                                         strategy_params=strategy_params,
                                         optimize_trend=optimize_trend,
                                         trend_wing=active_wing,
                                         trend_bounds=trend_bounds,
                                         optimize_htf=optimize_htf,
                                         htf_bias=active_htf))
                scores.append(score)
                history.append(details)

                sp_str = ""
                if strategy_params:
                    sp_str = " " + " ".join(f"{k}={v:.3f}" for k, v in sorted(strategy_params.items()))
                tf_str = f" TF={active_tf}" if (optimize_trend or active_wing > 0) else ""
                htf_str = f" HTF={active_htf}" if (optimize_htf or active_htf != "off") else ""
                status = "+" if score > 0 else "-"
                _report(f"[{status} {step+1}/{n_iterations}] P={polyorder} W={window_length} "
                        f"O={order} S={strategy_name:<14}{tf_str}{htf_str}{sp_str} -> "
                        f"profit={details.get('profit', 0):>8}  "
                        f"trades={details.get('total_trades', 0):>3}  "
                        f"wr={details.get('win_rate', 0):>6}  "
                        f"score={score:.2f}")

        best_idx = int(np.argmax(scores))
        best = history[best_idx]

        _report("")
        _report("===========================================")
        best_tf = best.get("trend_filter", "off")
        best_htf = best.get("htf_bias", "off")
        tf_best_str = f" TF={best_tf}" if (optimize_trend or best_tf != "off") else ""
        htf_best_str = f" HTF={best_htf}" if (optimize_htf or best_htf != "off") else ""
        _report(f" BEST: P={best['polyorder']} W={best['window_length']} "
                f"O={best['order']} S={best['strategy']}{tf_best_str}{htf_best_str}")
        sp = best.get("strategy_params", {})
        if sp:
            _report(f"       strategy params: {' '.join(f'{k}={v:.3f}' for k,v in sorted(sp.items()))}")
        _report(f"       profit={best['profit']}  trades={best['total_trades']}  "
                f"wr={best['win_rate']}  pf={best['profit_factor']}")
        _report("===========================================")

        settings = load_settings()
        tf_key = f"{symbol}_{timeframe}"
        is_savgol_strat = best["strategy"] not in _NON_SAVGOL_STRATEGIES
        rounded_sp = {k: round(float(v), 4) for k, v in sp.items()} if sp else {}
        for target_key in (symbol, tf_key):
            if target_key not in settings or not isinstance(settings[target_key], dict):
                settings[target_key] = {}
            if is_savgol_strat or "polyorder" not in settings[target_key]:
                settings[target_key]["polyorder"] = int(best["polyorder"])
                settings[target_key]["window_length"] = int(best["window_length"])
                settings[target_key]["order"] = int(best["order"])
            settings[target_key]["best_strategy"] = best["strategy"]
            if optimize_trend or best_tf != "off":
                settings[target_key]["trend_filter"] = best_tf
            if optimize_htf or best_htf != "off":
                settings[target_key]["htf_bias"] = best_htf
            if rounded_sp:
                settings[target_key]["strategy_params"] = dict(rounded_sp)
                psp = settings[target_key].get("per_strategy_params")
                if not isinstance(psp, dict):
                    psp = {}
                psp[best["strategy"]] = dict(rounded_sp)
                settings[target_key]["per_strategy_params"] = psp
        _report(f"[DONE] Best strategy: {best['strategy']} (saved to {symbol} & {tf_key})")
        save_settings(settings)

        save_opt_history(symbol, timeframe, strat_list, n_iterations,
                         start_str if start_str else str(start.date()),
                         end_str if end_str else str(end.date()),
                         best, history)
        _report(f"[DONE] Optimization saved to history.")

        _report(f"[DONE] Best params saved to settings.json for {symbol}")

        return best, history

    finally:
        mt5.shutdown()


def save_opt_history(symbol, timeframe, strategies, n_iterations,
                     start_date, end_date, best, history):
    os.makedirs(os.path.dirname(OPT_HISTORY_PATH), exist_ok=True)
    records = load_opt_history()
    entry = {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "strategies": strategies,
        "n_iterations": n_iterations,
        "start_date": start_date,
        "end_date": end_date,
        "best": best,
    }
    records.insert(0, entry)
    max_records = 200
    if len(records) > max_records:
        records = records[:max_records]
    with open(OPT_HISTORY_PATH, "w") as f:
        json.dump(records, f, indent=2)


def load_opt_history():
    if os.path.exists(OPT_HISTORY_PATH):
        try:
            with open(OPT_HISTORY_PATH, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def delete_opt_history(record_id):
    records = load_opt_history()
    records = [r for r in records if r.get("id") != record_id]
    with open(OPT_HISTORY_PATH, "w") as f:
        json.dump(records, f, indent=2)
    return records


def _norm_cdf(x):
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def _erf(x):
    from scipy.special import erf
    return erf(x)


def _norm_pdf(x):
    return np.exp(-0.5 * x ** 2) / np.sqrt(2.0 * np.pi)
