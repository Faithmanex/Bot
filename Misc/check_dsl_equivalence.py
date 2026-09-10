"""One-off equivalence check: DSL clones of Noir/Structure2 vs built-ins on real data."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from currency.modules.param_optimizer import _fetch_data, _clean_and_detect
from currency.modules.strategy import Strategy
from custom_strategies.engine import generate_signals

SYMBOL, TF = "Volatility 100 Index", "M5"
RR = 5.0

NOIR_DEF = {
    "name": "NoirClone",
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

S2_DEF = {
    "name": "S2Clone",
    "direction": "both",
    "params": [
        {"key": "min_expansion_ratio", "default": 0.10, "min": 0.0, "max": 0.5},
        {"key": "ob_retrace_level", "default": 1.0, "min": 0.5, "max": 1.0},
        {"key": "sl_fib", "default": 0.272, "min": 0.05, "max": 0.5},
    ],
    "conditions": [
        "(is_high & (high_0 > high_1) & (high_0 > low_0) & (low_0 < high_1) & ((high_1 - low_0) > 0) "
        "& ((high_0 - high_1) >= min_expansion_ratio * (high_1 - low_0))) | "
        "(is_low & (low_0 < low_1) & (low_0 < high_0) & (high_0 > low_1) & ((high_0 - low_1) > 0) "
        "& ((low_1 - low_0) >= min_expansion_ratio * (high_0 - low_1)))",
    ],
    "entry": "where(is_high, high_0 - ob_retrace_level * (high_0 - low_0), low_0 + ob_retrace_level * (high_0 - low_0))",
    "stop": "where(is_high, low_0 - sl_fib * (high_0 - low_0), high_0 + sl_fib * (high_0 - low_0))",
}


def compare(name, builtin_df, engine_df):
    """Every built-in signal must appear in the engine output with equal values.

    (The engine uses recency semantics - high_1 = 2nd most recent swing high -
    which is a superset of the built-ins' strict parity shifts when pivot
    sequences do not strictly alternate, so extra valid signals are allowed.)
    """
    b_map = {str(t): (e, s, tp) for t, e, s, tp in
             zip(builtin_df["Occurence"].astype(str), builtin_df["Entry"],
                 builtin_df["Stop_Loss"], builtin_df["Take_Profit"])}
    e_map = {str(t): (e, s, tp) for t, e, s, tp in
             zip(engine_df["Occurence"].astype(str), engine_df["Entry"],
                 engine_df["Stop_Loss"], engine_df["Take_Profit"])}
    missing = [t for t in b_map if t not in e_map]
    mismatched = [(t, b_map[t], e_map[t]) for t in b_map
                  if t in e_map and not np.allclose(b_map[t], e_map[t], rtol=0, atol=1e-9)]
    ok = not missing and not mismatched
    print(f"[{name}] builtin={len(b_map)} engine={len(e_map)} "
          f"missing={len(missing)} value-mismatched={len(mismatched)}")
    for t in missing[:5]:
        print("   MISSING", t)
    for t, b, e in mismatched[:5]:
        print("   DIFF", t, b, e)
    print(f"[{name}] -> {'SUBSET MATCH (values exact)' if ok else 'MISMATCH'}")
    return ok


def main():
    with open("currency/settings.json") as f:
        settings = json.load(f)
    cfg = settings.get(f"{SYMBOL}_{TF}", settings.get(SYMBOL, {}))

    df = _fetch_data(SYMBOL, TF, pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-08"))
    assert df is not None and len(df) > 100, "no data"
    _clean_and_detect(df, int(cfg["polyorder"]), int(cfg["window_length"]), int(cfg["order"]))
    print(f"data rows={len(df)} pivots={(df['Is_High'].notna() | df['Is_Low'].notna()).sum()}")

    strat = Strategy(df, symbol=SYMBOL, timeframe=TF)

    noir_ok = compare("Noir", strat.Noir(RR), generate_signals(NOIR_DEF, df, rr=RR))

    sp = cfg.get("strategy_params", {})
    builtin_s2 = strat.Structure2(
        RR,
        min_expansion_ratio=sp.get("min_expansion_ratio", 0.10),
        ob_retrace_level=sp.get("ob_retrace_level", 1.0),
        sl_fib=sp.get("sl_fib", 0.272),
    )
    s2_params = {k: sp.get(k, d) for k, d in
                 {"min_expansion_ratio": 0.10, "ob_retrace_level": 1.0, "sl_fib": 0.272}.items()}
    s2_ok = compare("Structure2", builtin_s2, generate_signals(S2_DEF, df, rr=RR, params=s2_params))

    sys.exit(0 if (noir_ok and s2_ok) else 1)


if __name__ == "__main__":
    main()
