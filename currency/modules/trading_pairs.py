# Volatility Indices list (all standard and 1-second synthetic volatility pairs)
volatility_indices = [
    "Volatility 10 Index",
    "Volatility 10 (1s) Index",
    "Volatility 25 Index",
    "Volatility 25 (1s) Index",
    "Volatility 50 Index",
    "Volatility 50 (1s) Index",
    "Volatility 75 Index",
    "Volatility 75 (1s) Index",
    "Volatility 100 Index",
    "Volatility 100 (1s) Index",
    "Volatility 150 (1s) Index",
    "Volatility 200 (1s) Index",
    "Volatility 250 (1s) Index",
    "Volatility 300 (1s) Index",
]

# Additional synthetic pairs
crash_boom_pairs = [
    "Crash 300 Index", "Crash 500 Index", "Crash 1000 Index",
    "Boom 300 Index", "Boom 500 Index", "Boom 1000 Index"
]

jump_step_pairs = [
    "Jump 10 Index", "Jump 25 Index", "Jump 50 Index", "Jump 75 Index", "Jump 100 Index",
    "Step Index", "Step 200 Index", "Step 500 Index"
]

synthetic_pairs = volatility_indices + crash_boom_pairs + jump_step_pairs

# Major Forex Pairs
major_pairs = [
    "XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NZDUSD", "USDCHF"
]

# Minor Forex Pairs
minor_pairs = [
    "AUDCAD", "AUDCHF", "AUDNZD", "AUDJPY", "EURAUD", "EURCAD", "EURCHF", "EURGBP",
    "EURJPY", "CADCHF", "CADJPY", "CHFJPY", "GBPCAD", "GBPAUD", "GBPCHF", "GBPJPY"
]

# Default active symbols for backtesting and analysis
symbols = volatility_indices

def get_volatility_symbols():
    """Returns a list of all 14 Volatility Index symbols."""
    return list(volatility_indices)

def get_all_synthetic_symbols():
    """Returns all synthetic indices including Volatility, Crash/Boom, Jump, and Step."""
    return list(synthetic_pairs)
