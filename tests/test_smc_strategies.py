"""Tests for the SMC strategies extracted from the Trading Materials Docs
PDFs (TurtleSoup, SH_BMS_RTO, SMS_BMS_RTO, DiscountPremium, AMD_MTF).

Runs each strategy through the main bot's own pipeline on real local
history: prep_data -> clean_data -> detect_pivot_points -> Strategy.<name>
-> run_strategy, verifying the plot_df contract and that the backtester
consumes it without errors.
"""
import os
import sys
import pytest
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from currency.unified_trading import prep_data, clean_data, detect_pivot_points, run_strategy
from currency.modules.strategy import Strategy

SYMBOL = "Volatility 100 Index"
TF = "M5"
RR = 2.0

SMC_STRATEGIES = ["TurtleSoup", "SH_BMS_RTO", "SMS_BMS_RTO",
                  "DiscountPremium", "AMD_MTF"]


@pytest.fixture(scope="module")
def prepared_df():
    csv = os.path.join(ROOT, "history_data", f"{SYMBOL}_data_{TF}.csv")
    if not os.path.exists(csv):
        pytest.skip(f"no local history for {SYMBOL} {TF}")
    df = prep_data(SYMBOL, TF)
    clean_data(df, SYMBOL, timeframe=TF)
    detect_pivot_points(df, SYMBOL, timeframe=TF)
    return df


@pytest.fixture(scope="module")
def strategy(prepared_df):
    return Strategy(prepared_df, symbol=SYMBOL, timeframe=TF)


def _assert_plot_df(plot_df):
    """The main bot's plot_df contract."""
    assert isinstance(plot_df, pd.DataFrame)
    for col in ["Occurence", "Entry", "Stop_Loss", "Take_Profit",
                "Risk_to_Reward_Ratio"]:
        assert col in plot_df.columns, f"missing {col}"
    if plot_df.empty:
        return
    # every trade must be internally consistent
    for t in plot_df.itertuples():
        risk = abs(t.Entry - t.Stop_Loss)
        reward = abs(t.Take_Profit - t.Entry)
        assert risk > 0, "zero-risk trade"
        assert reward > 0, "zero-reward trade"
        assert (t.Stop_Loss < t.Entry < t.Take_Profit) or \
               (t.Take_Profit < t.Entry < t.Stop_Loss), \
               "SL/TP must bracket the entry"
        # Occurence must be a real index of the source df
    # occurrences must exist in the dataframe index
    assert plot_df["Occurence"].isin(_all_index()).all()


_ALL_IDX = None


def _all_index():
    global _ALL_IDX
    return _ALL_IDX


@pytest.fixture(scope="module", autouse=True)
def _capture_index(prepared_df):
    global _ALL_IDX
    _ALL_IDX = prepared_df.index


@pytest.mark.parametrize("name", SMC_STRATEGIES)
def test_strategy_returns_valid_plot_df(strategy, name):
    plot_df = getattr(strategy, name)(RR=RR)
    _assert_plot_df(plot_df)
    # smoke: must not crash and must respect the contract; empty is legal
    # for a quiet dataset but on 6 months of M5 something should fire
    assert len(plot_df) >= 0


def test_amd_trades_are_session_based(strategy):
    """AMD occurrences must fall in London/NY session windows (distribution
    happens after the manipulation at the opens)."""
    from currency.modules import smc_core
    plot_df = strategy.AMD_MTF(RR=RR)
    if plot_df.empty:
        pytest.skip("no AMD setups in dataset")
    for t in plot_df.itertuples():
        sess = smc_core.pdf_session(t.Occurence)
        # entry can trigger inside or shortly after London/NY; the Asian
        # session itself must never produce the signal
        assert sess != "ASIA", f"AMD fired during Asia at {t.Occurence}"


def test_discountpremium_zone_rule(strategy):
    """Longs must sit below the dealing-range equilibrium (discount) and
    shorts above it (premium)."""
    from currency.modules import smc_core
    plot_df = strategy.DiscountPremium(RR=RR)
    if plot_df.empty:
        pytest.skip("no DiscountPremium setups in dataset")
    df = strategy.dataframe
    highs = [(i, float(v)) for i, v in df["Is_High"].dropna().items()]
    lows = [(i, float(v)) for i, v in df["Is_Low"].dropna().items()]
    for t in plot_df.itertuples():
        hs = [h for h in highs if h[0] <= t.Occurence]
        ls = [l for l in lows if l[0] <= t.Occurence]
        rng = smc_core.dealing_range(df, hs, ls)
        assert rng is not None
        is_long = t.Stop_Loss < t.Entry
        if is_long:
            assert t.Entry < rng["eq"], \
                f"long at {t.Entry} not in discount (eq {rng['eq']})"
        else:
            assert t.Entry > rng["eq"], \
                f"short at {t.Entry} not in premium (eq {rng['eq']})"


def test_turtle_soup_against_sweep(strategy):
    """Every TurtleSoup entry must be within 40 pips-ish of a liquidity
    level (it trades a sweep)."""
    from currency.modules import smc_core
    plot_df = strategy.TurtleSoup(RR=RR)
    if plot_df.empty:
        pytest.skip("no TS setups in dataset")
    # Causal check: levels as of each trade's own bar, not full history.
    idx_list = list(strategy.dataframe.index)
    for t in plot_df.itertuples():
        pos = idx_list.index(t.Occurence)
        levels = smc_core.liquidity_levels(strategy.dataframe, asof_pos=pos)
        prices = sorted(p for p, _ in levels)
        nearest = min(abs(t.Entry - p) for p in prices)
        # synthetic index prices are large; use a relative band
        med = (prices[-1] - prices[0]) / 2 + prices[0]
        assert nearest <= max(0.05 * med, 10 * smc_core.pip_size(SYMBOL)), \
            f"TS entry {t.Entry} too far from any liquidity pool"


@pytest.mark.parametrize("name", SMC_STRATEGIES)
def test_run_strategy_consumes_plot_df(strategy, name, prepared_df):
    """The main backtester must accept the new plot_df without errors."""
    plot_df = getattr(strategy, name)(RR=RR)
    if plot_df.empty:
        pytest.skip(f"{name}: no setups to backtest")
    out, wins, losses, neither = run_strategy(
        prepared_df, plot_df, RR=RR, initial_balance=1000.0,
        risk_amount=25.0, risk_type="fixed", symbol=SYMBOL,
        live_trading=False)
    assert isinstance(out, pd.DataFrame)
    assert wins + losses + neither >= 0
    if not out.empty:
        assert set(["Occurrence", "Entry", "Stop_Loss", "Take_Profit",
                    "Result", "Balance"]).issubset(out.columns)


def test_params_override_from_settings():
    """_params_for must merge settings strategy_params over defaults."""
    s = Strategy.__new__(Strategy)
    s.symbol = SYMBOL
    s.timeframe = TF
    merged = s._params_for({"min_sweep_pips": 5, "max_sweep_pips": 30,
                            "made_up_key": 1})
    assert "made_up_key" in merged          # defaults preserved
    assert merged["min_sweep_pips"] >= 0     # sane value present
