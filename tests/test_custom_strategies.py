import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from custom_strategies import engine
from custom_strategies.engine import (
    StrategyValidationError,
    delete_custom_strategy,
    generate_signals,
    parse_expression,
    save_custom_strategy,
    validate_definition,
)


def _swing_df():
    """Strictly alternating pivot sequence (H/L), one swing per row."""
    timestamps = pd.date_range("2024-01-01", periods=12, freq="5min")
    df = pd.DataFrame(index=timestamps)
    df["Is_High"] = [np.nan, 120.0, np.nan, 130.0, np.nan, np.nan, 125.0,
                     np.nan, 128.0, np.nan, np.nan, np.nan]
    df["Is_Low"] = [100.0, np.nan, 110.0, np.nan, 105.0, 112.0, np.nan,
                    108.0, np.nan, 106.0, np.nan, np.nan]
    return df


NOIR_DEF = {
    "name": "TestNoirClone",
    "description": "Noir expressed in the DSL",
    "direction": "both",
    "params": [
        {"key": "min_swing_low_ratio", "default": 1.1, "min": 1.0, "max": 2.0},
        {"key": "max_swing_low_ratio", "default": 3.0, "min": 2.0, "max": 5.0},
        {"key": "min_swing_high_ratio", "default": 1.2, "min": 1.0, "max": 2.5},
        {"key": "max_swing_high_ratio", "default": 3.0, "min": 2.0, "max": 5.0},
        {"key": "sl_mult", "default": 1.1, "min": 1.0, "max": 2.5},
    ],
    "conditions": [
        "is_low",
        "low_0 < low_1",
        "low_2 > low_1",
        "high_0 < high_1",
        "(low_1 - low_0) > min_swing_low_ratio * (high_0 - low_1)",
        "(low_1 - low_0) < max_swing_low_ratio * (high_0 - low_1)",
        "(high_1 - low_1) > min_swing_high_ratio * (high_1 - low_2)",
        "(high_1 - low_1) < max_swing_high_ratio * (high_1 - low_2)",
    ],
    "entry": "high_2",
    "stop": "high_2 + sl_mult * (high_1 - low_2)",
}


def test_signal_contract_columns_and_tp():
    defn = {
        "name": "ContractTest",
        "conditions": ["is_high", "high_0 > high_1"],
        "entry": "high_1 + 1.0",
        "stop": "low_0 - 1.0",
        "params": [],
        "direction": "both",
    }
    plot_df = generate_signals(defn, _swing_df(), rr=2.0)
    assert list(plot_df.columns) == ["Occurence", "Entry", "Stop_Loss",
                                     "Take_Profit", "Risk_to_Reward_Ratio"]
    assert not plot_df.empty
    longs = plot_df["Stop_Loss"] < plot_df["Entry"]
    assert (longs).any()
    exp_tp = plot_df["Entry"] + (plot_df["Entry"] - plot_df["Stop_Loss"]) * 2.0
    assert np.allclose(plot_df["Take_Profit"], exp_tp)


def _noir_fixture_df():
    """Strictly alternating pivots engineered to satisfy Noir exactly.

    Sequence (oldest -> newest): H2=130, L2=115, H1=140, L1=100, H0=105, L0=90
    Noir checks at the L0 row (defaults): L0<L1<L2 with (L1-L0)=10 in
    (1.1, 3.0)*(H0-L1)=5 ; H0<H1 with (H1-L1)=40 in (1.2, 3.0)*(H1-L2)=25.
    """
    timestamps = pd.date_range("2024-01-01", periods=8, freq="5min")
    df = pd.DataFrame(index=timestamps)
    df["Is_High"] = [130.0, np.nan, 140.0, np.nan, 105.0, np.nan, np.nan, np.nan]
    df["Is_Low"] = [np.nan, 115.0, np.nan, 100.0, np.nan, 90.0, np.nan, np.nan]
    return df


def test_matches_builtin_noir_on_strict_alternating_data():
    from currency.modules.strategy import Strategy
    df = _noir_fixture_df()
    builtin = Strategy(df, symbol="X", timeframe="M5").Noir(5.0)
    mine = generate_signals(NOIR_DEF, df, rr=5.0)
    assert len(builtin) == len(mine) == 1
    assert np.allclose(builtin["Entry"].to_numpy(float), mine["Entry"].to_numpy(float))
    assert np.allclose(builtin["Stop_Loss"].to_numpy(float), mine["Stop_Loss"].to_numpy(float))
    assert np.allclose(builtin["Take_Profit"].to_numpy(float), mine["Take_Profit"].to_numpy(float))
    assert np.allclose(mine["Entry"].to_numpy(float), [130.0])
    assert np.allclose(mine["Stop_Loss"].to_numpy(float), [130.0 + 1.1 * 25.0])


def test_params_override_defaults():
    defn = {
        "name": "ParamTest",
        "conditions": ["high_0 > high_1 * mult"],
        "entry": "high_0",
        "stop": "high_0 - sl",
        "params": [{"key": "mult", "default": 1.0, "min": 0.5, "max": 2.0},
                   {"key": "sl", "default": 2.0, "min": 0.5, "max": 5.0}],
        "direction": "both",
    }
    df = _swing_df()
    base = generate_signals(defn, df, rr=2.0)
    tight = generate_signals(defn, df, rr=2.0, params={"mult": 1.5, "sl": 2.0})
    assert len(tight) < len(base)


def test_direction_filter():
    defn = {
        "name": "DirTest",
        "conditions": ["low_0 < low_1"],
        "entry": "low_0",
        "stop": "low_0 + 2.0",  # short setup (stop above entry)
        "params": [],
        "direction": "short",
    }
    df = _swing_df()
    plot_df = generate_signals(defn, df, rr=2.0)
    assert not plot_df.empty
    assert (plot_df["Stop_Loss"] > plot_df["Entry"]).all()

    defn["direction"] = "long"
    assert generate_signals(defn, df, rr=2.0).empty


def test_validation_rejects_bad_names():
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "name": "Noir"})
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "name": "9bad name!"})
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "direction": "sideways"})


def test_validation_rejects_bad_params():
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "params": [{"key": "a", "default": 5, "min": 0, "max": 1}]})
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "params": [{"key": "a", "default": 0.5, "min": 1, "max": 0}]})
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "params": [{"key": "high_0", "default": 0.5, "min": 0, "max": 1}]})


def test_validation_rejects_missing_conditions():
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "conditions": []})
    with pytest.raises(StrategyValidationError):
        validate_definition({**NOIR_DEF, "entry": "", "stop": "low_0"})


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')",
    "(lambda: 1)()",
    "open('x')",
    "high_0.__class__",
    "[x for x in range(3)]",
    "{'a': 1}",
    "high_0 if True else low_0",
    "f(high_0)",
])
def test_security_rejects_dangerous_expressions(expr):
    allowed = {"high_0", "low_0", "high_1", "low_1"}
    with pytest.raises(StrategyValidationError):
        parse_expression(expr, allowed)


def test_security_rejects_unknown_names():
    with pytest.raises(StrategyValidationError):
        parse_expression("secret_file_variable > 1", {"high_0", "low_0"})


def test_arithmetic_and_functions_supported():
    allowed = {"high_0", "low_0", "high_1", "low_1", "thr"}
    for expr in [
        "abs(high_0 - low_0) > thr",
        "min(high_0, high_1) < low_0",
        "max(high_0, high_1) >= thr",
        "where(high_0 > low_0, high_0, low_0) < thr",
        "not (high_0 > low_0)",
        "high_0 / low_0 - 1 > thr / 100",
    ]:
        parse_expression(expr, allowed)


def test_where_function():
    defn = {
        "name": "WhereTest",
        "conditions": ["(is_high & (high_0 > high_1)) | (is_low & (low_0 < low_1))"],
        "entry": "where(is_high, high_0, low_0)",
        "stop": "where(is_high, low_0, high_0)",
        "params": [],
        "direction": "both",
    }
    plot_df = generate_signals(defn, _swing_df(), rr=1.5)
    assert len(plot_df) > 0
    highs = plot_df[plot_df["Stop_Loss"] < plot_df["Entry"]]
    assert len(highs) > 0


def test_save_list_delete_roundtrip():
    saved = save_custom_strategy(NOIR_DEF)
    try:
        assert saved["name"] == "TestNoirClone"
        fetched = engine.get_custom_strategy("TestNoirClone")
        assert fetched is not None
        assert fetched["entry"] == NOIR_DEF["entry"]
        names = [d["name"] for d in engine.list_custom_strategies()]
        assert "TestNoirClone" in names
    finally:
        assert delete_custom_strategy("TestNoirClone")
    assert engine.get_custom_strategy("TestNoirClone") is None


def test_optimizer_registration():
    from currency.modules import param_optimizer as po
    saved = save_custom_strategy(NOIR_DEF)
    try:
        engine.register_with_optimizer()
        assert "TestNoirClone" in po.STRATEGIES
        assert "min_swing_low_ratio" in po.STRATEGY_PARAM_BOUNDS["TestNoirClone"]
        assert po.STRATEGY_PARAM_NDIMS["TestNoirClone"] == 5
        x = po._encode_params(6, 11, 5, "TestNoirClone", ["TestNoirClone"])
        assert len(x) == 3 + 5
        p, w, o, s, sp, trend_wing, htf_bias = po._decode_params(x, ["TestNoirClone"])
        assert s == "TestNoirClone"
        assert trend_wing == 0
        assert htf_bias == "off"
        assert set(sp.keys()) == {"min_swing_low_ratio", "max_swing_low_ratio",
                                  "min_swing_high_ratio", "max_swing_high_ratio", "sl_mult"}
    finally:
        delete_custom_strategy("TestNoirClone")
        po.STRATEGIES.remove("TestNoirClone")
        for d in (po.STRATEGY_PARAM_DEFAULTS, po.STRATEGY_PARAM_BOUNDS,
                  po.STRATEGY_PARAM_KEYS, po.STRATEGY_PARAM_NDIMS):
            d.pop("TestNoirClone", None)


def test_builtin_metadata_shape():
    meta = engine.builtin_metadata()
    names = [m["name"] for m in meta]
    assert "Structure2" in names and "Noir" in names
    for m in meta:
        assert m["custom"] is False
        for p in m["params"]:
            if "choices" in p:
                assert p["default"] in p["choices"]
            else:
                assert p["min"] <= p["default"] <= p["max"]
