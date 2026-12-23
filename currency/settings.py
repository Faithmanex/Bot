import os
import json
from .modules.trading_pairs import symbols

def get_project_root():
    """Returns the absolute path to the project's root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_path(relative_path):
    """Returns the absolute path for a given relative path from the project root."""
    return os.path.join(get_project_root(), relative_path)

def save_settings(settings, settings_file="settings.json"):
    settings_path = get_path(f'currency/{settings_file}')
    with open(settings_path, "w") as file:
        json.dump(settings, file, indent=4)

def load_settings(settings_file="settings.json"):
    """Loads settings from a JSON file, applying default values for missing symbols."""
    settings_path = get_path(f'currency/{settings_file}')
    try:
        with open(settings_path, "r") as file:
            settings = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        settings = {}

    # Define default settings for symbols
    default_symbol_settings = {
        "polyorder": 6,
        "window_length": 7,
        "order": 5
    }

    # Merge defaults into every symbol already in the file
    # (covers sweep-saved symbols not in trading_pairs.symbols)
    all_symbols = set(symbols) | set(settings.keys())
    for symbol in all_symbols:
        if symbol not in settings:
            settings[symbol] = default_symbol_settings.copy()
        elif isinstance(settings[symbol], dict):
            for key, val in default_symbol_settings.items():
                if key not in settings[symbol]:
                    settings[symbol][key] = val

    return settings

def normalize_pivot_params(polyorder=6, window_length=7, order=5):
    """Enforce Savitzky-Golay and argrelextrema invariants:
    - window_length: odd integer >= 5
    - polyorder: integer with 1 <= polyorder < window_length
    - order: integer >= 1
    """
    try:
        wl = int(window_length)
    except (TypeError, ValueError):
        wl = 7
    if wl < 5:
        wl = 5
    if wl % 2 == 0:
        wl += 1

    try:
        po = int(polyorder)
    except (TypeError, ValueError):
        po = 6
    if po < 1:
        po = 1
    if po >= wl:
        po = max(1, wl - 1)

    try:
        od = int(order)
    except (TypeError, ValueError):
        od = 5
    if od < 1:
        od = 1

    return po, wl, od


def get_pivot_params(settings, symbol, timeframe=None):
    """Resolve and validate (polyorder, window_length, order, source_key).
    Lookup order: '{symbol}_{timeframe}' -> '{symbol}' -> 'SMC_defaults' -> defaults.
    """
    source_key = "default"
    cfg = {}
    if isinstance(settings, dict):
        tf_key = f"{symbol}_{timeframe}" if timeframe else None
        if tf_key and isinstance(settings.get(tf_key), dict):
            cfg = settings[tf_key]
            source_key = tf_key
        elif isinstance(settings.get(symbol), dict):
            cfg = settings[symbol]
            source_key = symbol
        elif isinstance(settings.get("SMC_defaults"), dict):
            cfg = settings["SMC_defaults"]
            source_key = "SMC_defaults"
    po, wl, od = normalize_pivot_params(
        cfg.get("polyorder", 6),
        cfg.get("window_length", 7),
        cfg.get("order", 5),
    )
    return po, wl, od, source_key


# Constants for directory paths
HISTORY_DATA_DIR = get_path("history_data")
BACKTEST_SUMMARY_DIR = get_path("backtest_summary")
ORDER_DB = get_path("sent_limits.csv")
OPT_HISTORY_PATH = get_path("currency/opt_history.json")
