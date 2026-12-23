"""Single source of truth for built-in strategy execution metadata.

Centralizes market-entry flags, Savitzky-Golay dependencies, and chart pivot
counts so adding or updating a strategy requires updating one definition here.
"""

BUILTIN_STRATEGY_SPECS = {
    "Noir": {"market_entry": False, "uses_savgol": True, "pivot_count": 6},
    "BreakerBlock": {"market_entry": False, "uses_savgol": True, "pivot_count": 5},
    "DoubleTop": {"market_entry": False, "uses_savgol": True, "pivot_count": 5},
    "TripleTop": {"market_entry": False, "uses_savgol": True, "pivot_count": 5},
    "Structure2": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "Structure2_MTF": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "TurtleSoup": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "SH_BMS_RTO": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "SMS_BMS_RTO": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "DiscountPremium": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "AMD_MTF": {"market_entry": False, "uses_savgol": True, "pivot_count": 3},
    "LuxAlgoSMC": {"market_entry": False, "uses_savgol": False, "pivot_count": 3},
    "ChochPullbackRetest": {"market_entry": True, "uses_savgol": False, "pivot_count": 3},
    "ChochScalper": {"market_entry": True, "uses_savgol": False, "pivot_count": 2},
    "MTF_TrendBreakout": {"market_entry": True, "uses_savgol": False, "pivot_count": 3},
}

MARKET_ENTRY_STRATEGIES = frozenset(
    name for name, spec in BUILTIN_STRATEGY_SPECS.items() if spec["market_entry"]
)

NON_SAVGOL_STRATEGIES = frozenset(
    name for name, spec in BUILTIN_STRATEGY_SPECS.items() if not spec["uses_savgol"]
)

STRATEGY_PIVOT_COUNTS = {
    name: spec["pivot_count"] for name, spec in BUILTIN_STRATEGY_SPECS.items()
}


def is_market_entry_strategy(strategy_name):
    return strategy_name in MARKET_ENTRY_STRATEGIES


def uses_savgol_pivots(strategy_name):
    return strategy_name not in NON_SAVGOL_STRATEGIES


def get_pivot_count(strategy_name, default=3):
    return STRATEGY_PIVOT_COUNTS.get(strategy_name, default)
