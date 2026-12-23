import pandas as pd
import numpy as np

class Strategy:
    def __init__(self, dataframe, symbol=None, timeframe=None):
        self.symbol = symbol
        self.timeframe = timeframe
        self.dataframe = dataframe
        self.fibonacci_levels = [0, 0.272, 0.382, 0.5, 0.618, 0.786, 1, 1.361, 1.836]
        self.new_df = dataframe.loc[dataframe["Is_High"].notna() | dataframe["Is_Low"].notna()].copy()

        # Prepare shifted columns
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

    def Noir(self, RR):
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
            ((self.new_df['low_shift_2'] - self.new_df['low_shift_0']) > (110 / 100 * (self.new_df['high_shift_1'] - self.new_df['low_shift_2']))) &
            ((self.new_df['low_shift_2'] - self.new_df['low_shift_0']) < (300 / 100 * (self.new_df['high_shift_1'] - self.new_df['low_shift_2']))) &
            ((self.new_df['high_shift_3'] - self.new_df['low_shift_2']) > (120 / 100 * (self.new_df['high_shift_3'] - self.new_df['low_shift_4']))) &
            ((self.new_df['high_shift_3'] - self.new_df['low_shift_2']) < (300 / 100 * (self.new_df['high_shift_3'] - self.new_df['low_shift_4'])))
        )

        new_df_filtered = self.new_df[conditions]

        occurences = []
        entries = []
        stop_losses = []
        take_profits = []

        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_4']
            entry_price = new_df_filtered['high_shift_5']
            stop_loss = new_df_filtered['high_shift_5'] + (block_range * 1.1)
            take_profit = entry_price - ((stop_loss - entry_price) * RR)

            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()

        plot_df = pd.DataFrame({
            "Occurence": occurences,
            "Entry": entries,
            "Stop_Loss": stop_losses,
            "Take_Profit": take_profits,
        })
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"]
        )

        return plot_df

    def BreakerBlock(self, RR):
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
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (200 / 100 * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )

        new_df_filtered = self.new_df[conditions]

        occurences = []
        entries = []
        stop_losses = []
        take_profits = []

        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_2']
            entry_price = new_df_filtered['low_shift_2']
            stop_loss = new_df_filtered['high_shift_1'] + (block_range * self.fibonacci_levels[1])
            take_profit = entry_price - ((stop_loss - entry_price) * RR)

            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()

        plot_df = pd.DataFrame({
            "Occurence": occurences,
            "Entry": entries,
            "Stop_Loss": stop_losses,
            "Take_Profit": take_profits,
        })
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"]
        )

        return plot_df

    def DoubleTop(self, RR):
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
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (200 / 100 * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )

        new_df_filtered = self.new_df[conditions]

        occurences = []
        entries = []
        stop_losses = []
        take_profits = []

        if not new_df_filtered.empty:
            lower_tolerance = new_df_filtered['high_shift_3'] - (new_df_filtered['low_shift_2'] * np.tan(0.02))
            upper_tolerance = new_df_filtered['high_shift_3'] + (new_df_filtered['low_shift_2'] * np.tan(0.02))
            mask = (upper_tolerance >= new_df_filtered['high_shift_1']) & (new_df_filtered['high_shift_1'] >= lower_tolerance)

            valid_df = new_df_filtered[mask]
            if not valid_df.empty:
                occurences = valid_df.index.tolist()
                block_range = valid_df['high_shift_3'] - valid_df['low_shift_2']
                entry_price = valid_df['low_shift_2'] - block_range
                stop_loss = valid_df['high_shift_1'] + (block_range * self.fibonacci_levels[1])
                take_profit = entry_price - ((stop_loss - entry_price) * RR)

                entries = entry_price.tolist()
                stop_losses = stop_loss.tolist()
                take_profits = take_profit.tolist()

        plot_df = pd.DataFrame({
            "Occurence": occurences,
            "Entry": entries,
            "Stop_Loss": stop_losses,
            "Take_Profit": take_profits,
        })
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"]
        )

        return plot_df

    def TripleTop(self, RR):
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
            ((self.new_df['high_shift_1'] - self.new_df['low_shift_0']) > (200 / 100 * (self.new_df['high_shift_1'] - self.new_df['low_shift_2'])))
        )

        new_df_filtered = self.new_df[conditions]

        occurences = []
        entries = []
        stop_losses = []
        take_profits = []

        if not new_df_filtered.empty:
            occurences = new_df_filtered.index.tolist()
            block_range = new_df_filtered['high_shift_3'] - new_df_filtered['low_shift_2']
            entry_price = new_df_filtered['low_shift_2'] - block_range
            stop_loss = new_df_filtered['high_shift_1'] + (block_range * self.fibonacci_levels[1])
            take_profit = entry_price - ((stop_loss - entry_price) * RR)

            entries = entry_price.tolist()
            stop_losses = stop_loss.tolist()
            take_profits = take_profit.tolist()

        plot_df = pd.DataFrame({
            "Occurence": occurences,
            "Entry": entries,
            "Stop_Loss": stop_losses,
            "Take_Profit": take_profits,
        })
        plot_df["Risk_to_Reward_Ratio"] = (plot_df["Take_Profit"] - plot_df["Entry"]) / (
            plot_df["Entry"] - plot_df["Stop_Loss"]
        )

        return plot_df

    def Structure2(self, RR, min_expansion_ratio=None, ob_retrace_level=None, sl_fib=None):
        """
        Structure 2 Strategy (Break of Structure + Order Block Retest):
        - Bullish BOS: High_0 breaks above previous Swing High_2 with minimum expansion ratio.
          Order Block (Demand) is at Swing Low_1 (origin of the breakout leg).
          Retest entry at OB level with Stop Loss below OB extreme and Take Profit at RR target.
        - Bearish BOS: Low_0 breaks below previous Swing Low_2 with minimum expansion ratio.
          Order Block (Supply) is at Swing High_1 (origin of the breakdown leg).
          Retest entry at OB level with Stop Loss above OB extreme and Take Profit at RR target.
        """
        sp = self._load_strategy_params("Structure2")

        if min_expansion_ratio is None:
            min_expansion_ratio = float(sp.get("min_expansion_ratio", 0.10))
        if ob_retrace_level is None:
            ob_retrace_level = float(sp.get("ob_retrace_level", 1.0))
        if sl_fib is None:
            sl_fib = float(sp.get("sl_fib", self.fibonacci_levels[1] if len(self.fibonacci_levels) > 1 else 0.272))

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

    def Structure2_MTF(self, RR, htf="H4", min_expansion_ratio=None, ob_retrace_level=None, sl_fib=None):
        """
        Top-Down Multi-Timeframe Structure 2 Strategy (4H BOS/OB -> Lower Timeframe Refined Entry):
        - Higher Timeframe (4H): Identifies major Break of Structure (BOS) and registers active Supply/Demand Order Blocks.
        - Lower Timeframe (M15/M5): Waits for price to retrace into the active 4H Order Block zone.
          Once inside, waits for a lower-timeframe confirmation BOS in the direction of the 4H zone.
          Enters on LTF Order Block retest with a tight LTF-based stop loss and dynamic TP.
        """
        # Ensure HTF alignment on dataframe if not already present
        if "in_htf_bull_ob" not in self.dataframe.columns:
            try:
                from currency.unified_trading import get_htf_data, detect_and_align_htf_order_blocks
                htf_df = get_htf_data(self.symbol, self.dataframe, htf=htf)
                detect_and_align_htf_order_blocks(self.dataframe, htf_df)
                for col in ["in_htf_bull_ob", "htf_bull_ob_low", "htf_bull_ob_high", "in_htf_bear_ob", "htf_bear_ob_low", "htf_bear_ob_high"]:
                    if col in self.dataframe.columns:
                        self.new_df[col] = self.dataframe.loc[self.new_df.index, col]
            except Exception as e:
                print(f"[WARN] MTF alignment in Strategy: {e}")

        # Run LTF Structure2 detection
        raw_df = self.Structure2(RR, min_expansion_ratio=min_expansion_ratio, ob_retrace_level=ob_retrace_level, sl_fib=sl_fib)
        if raw_df.empty:
            return raw_df

        # Filter trades: Bullish trades must be inside an active HTF Demand Order Block; Bearish trades inside HTF Supply Order Block
        mtf_trades = []
        for _, trade in raw_df.iterrows():
            occ = trade["Occurence"]
            is_buy = trade["Stop_Loss"] < trade["Entry"]

            if occ in self.dataframe.index:
                row = self.dataframe.loc[occ]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
            else:
                loc = int(np.abs(self.dataframe.index - occ).argmin())
                row = self.dataframe.iloc[loc]

            if is_buy:
                in_ob = bool(row.get("in_htf_bull_ob", False))
                if not in_ob:
                    loc = self.dataframe.index.get_loc(occ) if occ in self.dataframe.index else int(np.abs(self.dataframe.index - occ).argmin())
                    recent = self.dataframe.iloc[max(0, loc - 10):loc + 1]
                    in_ob = recent["in_htf_bull_ob"].any() if "in_htf_bull_ob" in recent.columns else False

                if in_ob:
                    mtf_trades.append(trade.to_dict())
            else:
                in_ob = bool(row.get("in_htf_bear_ob", False))
                if not in_ob:
                    loc = self.dataframe.index.get_loc(occ) if occ in self.dataframe.index else int(np.abs(self.dataframe.index - occ).argmin())
                    recent = self.dataframe.iloc[max(0, loc - 10):loc + 1]
                    in_ob = recent["in_htf_bear_ob"].any() if "in_htf_bear_ob" in recent.columns else False

                if in_ob:
                    mtf_trades.append(trade.to_dict())

        if mtf_trades:
            res_df = pd.DataFrame(mtf_trades)
            res_df.sort_values("Occurence", inplace=True)
            res_df.reset_index(drop=True, inplace=True)
            return res_df
        else:
            return pd.DataFrame(columns=["Occurence", "Entry", "Stop_Loss", "Take_Profit", "Risk_to_Reward_Ratio"])

    # ------------------------------------------------------------ SMC PDFs
    # Strategies extracted from "Trading Materials Docs/" PDFs, implemented
    # in currency/modules/smc_core.py (see that file for the full rule set).

    def _smc_context(self):
        """Liquidity map + pip size shared by the SMC strategies."""
        from . import smc_core
        pip = smc_core.pip_size(self.symbol, self.dataframe)
        levels = smc_core.liquidity_levels(self.dataframe)
        return smc_core, pip, levels

    def _params_for(self, defaults):
        """Per-symbol strategy params from settings, falling back to the
        provided defaults (same mechanism Structure2 uses)."""
        sp = {}
        try:
            from currency.settings import load_settings
            cfg = load_settings()
            key = f"{self.symbol}_{self.timeframe}" if (self.symbol and self.timeframe) else self.symbol
            if key in cfg:
                sp = cfg[key].get("strategy_params", {})
            elif self.symbol in cfg:
                sp = cfg[self.symbol].get("strategy_params", {})
        except Exception:
            try:
                from ..settings import load_settings
                cfg = load_settings()
                key = f"{self.symbol}_{self.timeframe}" if (self.symbol and self.timeframe) else self.symbol
                if key in cfg:
                    sp = cfg[key].get("strategy_params", {})
                elif self.symbol in cfg:
                    sp = cfg[self.symbol].get("strategy_params", {})
            except Exception:
                pass
        return {**defaults, **{k: v for k, v in sp.items() if k in defaults}}

    def TurtleSoup(self, RR):
        """Wade FX Turtle Soup: a 5-20 pip sweep of a liquidity pool (old
        high/low, equal highs/lows) that closes back on the other side.
        Trade against the sweep; SL beyond the sweep extreme (10 pip min);
        TP at the opposing liquidity pool when it pays >= 1R, else RR."""
        smc_core, pip, levels = self._smc_context()
        p = self._params_for({"min_sweep_pips": 5, "max_sweep_pips": 30})
        trades = smc_core.find_turtle_soup(
            self.dataframe, levels, pip, RR,
            min_sweep_pips=p["min_sweep_pips"],
            max_sweep_pips=p["max_sweep_pips"])
        return smc_core.trades_to_plot_df(trades)

    def SH_BMS_RTO(self, RR):
        """Wade FX SH + BMS + RTO: liquidity sweep (stop hunt), break of
        structure confirming it, then entry on the return to the order
        block. SL 0.272 beyond the OB, TP at opposing liquidity or RR."""
        smc_core, pip, levels = self._smc_context()
        p = self._params_for({"max_bms_age_bars": 48})
        trades = smc_core.find_bms_rto(
            self.dataframe, levels, pip, RR, kind="SH",
            max_bms_age_bars=p["max_bms_age_bars"])
        return smc_core.trades_to_plot_df(trades)

    def SMS_BMS_RTO(self, RR):
        """Wade FX SMS + BMS + RTO: failure swing (trend fails to extend),
        break of structure confirming the reversal, entry on the order
        block retest."""
        smc_core, pip, levels = self._smc_context()
        p = self._params_for({"max_bms_age_bars": 48})
        trades = smc_core.find_bms_rto(
            self.dataframe, levels, pip, RR, kind="SMS",
            max_bms_age_bars=p["max_bms_age_bars"])
        return smc_core.trades_to_plot_df(trades)

    def DiscountPremium(self, RR):
        """Discount & Premium PDF: BOS retest entries filtered by the Fib
        0.5 equilibrium of the dealing range - longs only in the discount,
        shorts only in the premium."""
        smc_core, pip, levels = self._smc_context()
        trades = smc_core.find_discountpremium(self.dataframe, levels, pip, RR)
        return smc_core.trades_to_plot_df(trades)

    def AMD_MTF(self, RR, htf="H1"):
        """Wade FX AMD (Accumulation, Manipulation, Distribution): Asian
        session range = accumulation; London/NY open sweeps the Asian
        high/low = manipulation (liquidity raid); distribution runs the
        opposite way - enter on the LTF order block of the distribution
        leg, aligned with the HTF BOS bias (top-down, STRUCTURE_2 PDF)."""
        smc_core, pip, levels = self._smc_context()
        htf_df = None
        try:
            from currency.unified_trading import get_htf_data
            htf_df = get_htf_data(self.symbol, self.dataframe, htf=htf)
        except Exception:
            htf_df = None
        trades = smc_core.find_amd(self.dataframe, pip, RR, htf_df=htf_df)
        return smc_core.trades_to_plot_df(trades)

    # ------------------------------------------------------------- LuxAlgo SMC
    # Port of the "Smart Money Concepts [LuxAlgo]" indicator, implemented in
    # currency/modules/luxalgo_smc.py (see that file for the full rule set).

    def LuxAlgoSMC(self, RR):
        """LuxAlgo SMC: BOS / CHoCH on swing (and optionally internal)
        structure. Entry on the order block created by the break - a limit
        inside the block by default (`lux_ob_retrace_level`), or at the break
        close with `entry_mode="breakout"`. Stop beyond the block by
        `sl_buffer_fib` with a minimum stop; target at the nearest opposing
        liquidity pool paying >= 1R, else the RR multiple. Optional
        confluence filters: active fair value gap and premium/discount."""
        from . import luxalgo_smc
        from .smc_core import pip_size

        pip = pip_size(self.symbol, self.dataframe)
        p = luxalgo_smc.params_for(self.symbol, self.timeframe)
        trades = luxalgo_smc.find_luxalgo_smc(self.dataframe, pip, RR, p)
        return luxalgo_smc.trades_to_plot_df(trades)

    def ChochPullbackRetest(self, RR=None):
        """Boss pattern (approved v3): Strong High/Low rejection,
        CHoCH crossing the last HL/LH, entry AFTER a pullback close
        to the crossed level, SL beyond the Strong High/Low.
        When RR > 0 is provided, Take_Profit is set using that RR
        multiple of |Entry - Stop_Loss|; otherwise falls back to the
        structural Weak Low/High target."""
        from .choch_pullback_retest import find_signals
        trades = find_signals(self.dataframe, sl_anchor="prev")
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
                "Risk_to_Reward_Ratio"]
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

    def _load_strategy_params(self, strategy_name):
        """Load per-strategy params from settings.json (timeframe key > symbol key).
        Checks ``per_strategy_params[strategy_name]`` first so multiple strategies
        coexist cleanly on the same symbol/timeframe, then falls back to legacy
        ``strategy_params``."""
        try:
            from ..settings import load_settings
            cfg = load_settings()
            if not isinstance(cfg, dict):
                return {}
            keys = []
            if self.symbol and self.timeframe:
                keys.append(f"{self.symbol}_{self.timeframe}")
            if self.symbol:
                keys.append(self.symbol)
            for k in keys:
                entry = cfg.get(k)
                if not isinstance(entry, dict):
                    continue
                psp = entry.get("per_strategy_params")
                if isinstance(psp, dict) and isinstance(psp.get(strategy_name), dict):
                    return dict(psp[strategy_name])
                if isinstance(entry.get("strategy_params"), dict):
                    if entry.get("best_strategy") in (None, strategy_name):
                        return dict(entry["strategy_params"])
        except Exception:
            pass
        return {}

    def ChochScalper(self, RR=None):
        """Fast causal Change of Character (CHoCH) scalper using micro
        fractal swings and market entry on the next bar's open."""
        from .choch_scalper import find_signals
        params = self._load_strategy_params("ChochScalper")
        rr_val = float(RR) if RR is not None and float(RR) > 0 else 2.0
        trades = find_signals(self.dataframe, rr=rr_val, **params)
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
                "Risk_to_Reward_Ratio"]
        if trades.empty:
            return pd.DataFrame(columns=cols)
        return trades[cols].reset_index(drop=True)

    def MTF_TrendBreakout(self, RR=5.0):
        """Multi-Timeframe Trend Breakout (H4 + D1 Dual-EMA bias + CHOP guard +
        Donchian expansion breakout + ATR stop). Pair with Close-only trail_1r."""
        from .mtf_trend_breakout import find_signals
        params = self._load_strategy_params("MTF_TrendBreakout")
        rr_val = float(RR) if RR is not None and float(RR) > 0 else 5.0
        trades = find_signals(self.dataframe, rr=rr_val, symbol=self.symbol, **params)
        cols = ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
                "Risk_to_Reward_Ratio"]
        if trades.empty:
            return pd.DataFrame(columns=cols)
        return trades[cols].reset_index(drop=True)
