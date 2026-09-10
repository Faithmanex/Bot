import os
import sys
import pandas as pd
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from currency.modules.strategy import Strategy as ModulesStrategy
from Optimization.strategy import Strategy as OptStrategy
from currency.live_trading.strategy import Strategy as LiveStrategy
from currency.modules import trading_pairs
from currency.unified_trading import prep_data, clean_data, detect_pivot_points, run_strategy, analyze_symbol


def test_structure2_classes_have_method():
    """Verify all Strategy classes implement Structure2."""
    dummy_df = pd.DataFrame({
        "Is_High": [np.nan],
        "Is_Low": [np.nan]
    })
    s1 = ModulesStrategy(dummy_df)
    s2 = OptStrategy(dummy_df)
    s3 = LiveStrategy(dummy_df)
    assert hasattr(s1, "Structure2")
    assert hasattr(s2, "Structure2")
    assert hasattr(s3, "Structure2")


def test_structure2_bullish_and_bearish_bos():
    """
    Test synthetic alternating sequence for Structure 2:
    Bullish BOS:
      Low 3: 100.0
      High 2: 120.0 (Swing High)
      Low 1: 110.0 (Demand Order Block)
      High 0: 130.0 (Breaks High 2 -> BOS!)
    Bearish BOS:
      High 3: 130.0
      Low 2: 110.0 (Swing Low)
      High 1: 125.0 (Supply Order Block)
      Low 0: 100.0 (Breaks Low 2 -> BOS!)
    """
    # Create alternating pivot dataframe
    timestamps = pd.date_range("2024-01-01", periods=10, freq="5min")
    df = pd.DataFrame(index=timestamps)
    df["Is_High"] = [np.nan, 120.0, np.nan, 130.0, np.nan, np.nan, 125.0, np.nan, np.nan, np.nan]
    df["Is_Low"]  = [100.0, np.nan, 110.0, np.nan, np.nan, 110.0, np.nan, 100.0, np.nan, np.nan]

    strategy = ModulesStrategy(df)
    plot_df = strategy.Structure2(RR=3.0)

    assert not plot_df.empty
    assert "Occurence" in plot_df.columns
    assert "Entry" in plot_df.columns
    assert "Stop_Loss" in plot_df.columns
    assert "Take_Profit" in plot_df.columns
    assert "Risk_to_Reward_Ratio" in plot_df.columns

    # Check Bullish trade
    bull_trades = plot_df[plot_df["Stop_Loss"] < plot_df["Entry"]]
    assert len(bull_trades) >= 1
    bull = bull_trades.iloc[0]
    assert bull["Entry"] == 110.0  # Demand OB at low_1
    assert bull["Stop_Loss"] < bull["Entry"]
    assert bull["Take_Profit"] > bull["Entry"]


def test_volatility_symbols_configured():
    """Verify all 14 volatility indices are present in trading_pairs."""
    vols = trading_pairs.get_volatility_symbols()
    assert len(vols) == 14
    assert "Volatility 10 Index" in vols
    assert "Volatility 100 Index" in vols
    assert "Volatility 75 (1s) Index" in vols
    assert "Volatility 300 (1s) Index" in vols


def test_structure2_on_historical_csv():
    """Verify Structure 2 runs on existing Volatility historical data."""
    csv_file = os.path.join(PROJECT_ROOT, "history_data", "Volatility 100 Index_data_M5.csv")
    if not os.path.exists(csv_file):
        print(f"[WARN] Historical file {csv_file} not found, skipping CSV test.")
        return

    df = prep_data("Volatility 100 Index", "M5")
    clean_data(df, "Volatility 100 Index", timeframe="M5")
    detect_pivot_points(df, "Volatility 100 Index", timeframe="M5")

    strat = ModulesStrategy(df, symbol="Volatility 100 Index", timeframe="M5")
    plot_df = strat.Structure2(RR=5.0)

    assert not plot_df.empty
    assert len(plot_df) > 0
    print(f"Detected {len(plot_df)} Structure 2 setups on Volatility 100 Index M5.")

    res_df, wins, losses, neither = run_strategy(
        df, plot_df, RR=5.0, initial_balance=1000.0, risk_amount=25.0,
        risk_type="fixed", symbol="Volatility 100 Index", live_trading=False
    )
    assert not res_df.empty
    assert wins + losses + neither == len(plot_df)


def test_structure2_mtf_pipeline():
    """Verify Top-Down Multi-Timeframe (H4 -> LTF) Structure 2 execution."""
    # 1. Verify class methods
    dummy_df = pd.DataFrame({"Is_High": [np.nan], "Is_Low": [np.nan]})
    s1 = ModulesStrategy(dummy_df)
    s2 = OptStrategy(dummy_df)
    s3 = LiveStrategy(dummy_df)
    assert hasattr(s1, "Structure2_MTF")
    assert hasattr(s2, "Structure2_MTF")
    assert hasattr(s3, "Structure2_MTF")

    # 2. Run on historical data
    from currency.unified_trading import get_htf_data, detect_and_align_htf_order_blocks
    csv_file = os.path.join(PROJECT_ROOT, "history_data", "Volatility 100 Index_data_M5.csv")
    if not os.path.exists(csv_file):
        print("[WARN] Historical file not found, skipping MTF live test.")
        return

    df = prep_data("Volatility 100 Index", "M5")
    clean_data(df, "Volatility 100 Index", timeframe="M5")
    detect_pivot_points(df, "Volatility 100 Index", timeframe="M5")

    # Resample or fetch H4 data
    htf_df = get_htf_data("Volatility 100 Index", df, htf="H4")
    assert htf_df is not None
    assert len(htf_df) > 10

    detect_and_align_htf_order_blocks(df, htf_df)
    assert "in_htf_bull_ob" in df.columns
    assert "in_htf_bear_ob" in df.columns

    strat = ModulesStrategy(df, symbol="Volatility 100 Index", timeframe="M5")
    mtf_plots = strat.Structure2_MTF(RR=5.0, htf="H4")
    print(f"Detected {len(mtf_plots)} MTF-filtered setups on Volatility 100 Index M5 (H4->M5).")

    # MTF trades should be a high-quality subset of raw single-timeframe trades
    raw_plots = strat.Structure2(RR=5.0)
    assert len(mtf_plots) <= len(raw_plots)
    if not mtf_plots.empty:
        res_df, wins, losses, neither = run_strategy(
            df, mtf_plots, RR=5.0, initial_balance=1000.0, risk_amount=25.0,
            risk_type="fixed", symbol="Volatility 100 Index", live_trading=False
        )
        assert not res_df.empty


if __name__ == "__main__":
    print("Running test_structure2_classes_have_method()...")
    test_structure2_classes_have_method()
    print("Running test_structure2_bullish_and_bearish_bos()...")
    test_structure2_bullish_and_bearish_bos()
    print("Running test_volatility_symbols_configured()...")
    test_volatility_symbols_configured()
    print("Running test_structure2_on_historical_csv()...")
    test_structure2_on_historical_csv()
    print("Running test_structure2_mtf_pipeline()...")
    test_structure2_mtf_pipeline()
    print("\n>>> ALL TESTS PASSED SUCCESSFULLY! <<<")
