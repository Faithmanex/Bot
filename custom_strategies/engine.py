"""
Custom Strategy Engine
======================
User-defined strategies live as JSON files in custom_strategies/ and are
created/edited/optimized directly from the web UI (Strategy Lab).

A strategy definition looks like:

{
    "name": "OB_Retest",
    "description": "Break of structure followed by an order-block retest",
    "direction": "both",                # both | long | short
    "params": [
        {"key": "ob_retrace_level", "default": 1.0, "min": 0.5, "max": 1.0},
        {"key": "sl_fib",           "default": 0.272, "min": 0.05, "max": 0.5}
    ],
    "conditions": [
        "(is_high & (high_0 > high_1) & (high_0 > low_0)) | (is_low & (low_0 < low_1))"
    ],
    "entry": "where(is_high, high_0 - ob_retrace_level * (high_0 - low_0), "
             "low_0 + ob_retrace_level * (high_0 - low_0))",
    "stop":  "where(is_high, low_0 - sl_fib * (high_0 - low_0), "
             "high_0 + sl_fib * (high_0 - low_0))"
}

Signal semantics
----------------
- Signals are evaluated on every confirmed swing pivot (rows where Is_High or
  Is_Low is set by the pivot detector).
- high_k is the k-th most recent confirmed swing high (high_0 = most recent);
  low_k is the same for swing lows.
- is_high / is_low flag the pivot type of the row being evaluated.
- Take Profit is always derived from RR: TP = entry +/- |entry - stop| * RR,
  with the sign implied by entry vs stop (stop < entry => long).
- Every expression is parsed with a whitelisted AST evaluator -- no eval() of
  arbitrary user code, only arithmetic, comparisons, boolean logic and the
  helper functions abs/min/max/where.
"""

import ast
import json
import operator
import os
import re

import numpy as np
import pandas as pd

CUSTOM_STRATEGIES_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_SWING_LOOKBACK = 5  # high_0 .. high_5 / low_0 .. low_5

BUILTIN_STRATEGY_NAMES = [
    "Structure2", "Structure2_MTF", "Noir", "BreakerBlock", "DoubleTop", "TripleTop",
    "TurtleSoup", "SH_BMS_RTO", "SMS_BMS_RTO", "DiscountPremium", "AMD_MTF",
    "LuxAlgoSMC", "ChochPullbackRetest", "ChochScalper", "MTF_TrendBreakout",
]

BUILTIN_DESCRIPTIONS = {
    "Structure2": "Break of Structure + Order Block retest. Bullish BOS enters on demand-zone retest; bearish BOS on supply-zone retest. Params: min_expansion_ratio (min breakout leg vs prior range), ob_retrace_level (entry retrace depth), sl_fib (stop beyond zone).",
    "Structure2_MTF": "Top-down Structure2: H4 BOS/OB zones filter lower-timeframe Structure2 entries.",
    "Noir": "Five-swing short setup: lower low after a shrinking pullback, sized against the prior down-leg.",
    "BreakerBlock": "Breaker block short: prior low swept through after a higher high, sized against the breakout leg.",
    "DoubleTop": "Double top short: two swing highs within a tolerance band, entry below the neckline.",
    "TripleTop": "Triple-top style short: same structure as BreakerBlock with a deeper projected entry.",
    "TurtleSoup": "ICT Turtle Soup: liquidity sweep of a recent swing high/low followed by a sharp rejection back inside the range.",
    "SH_BMS_RTO": "Stop Hunt → Break of Market Structure → Return to Order Block setup on swing pivots.",
    "SMS_BMS_RTO": "Shift in Market Structure → Break of Market Structure → Return to Order Block continuation setup.",
    "DiscountPremium": "Premium/Discount zone model: longs strictly in discount below equilibrium, shorts in premium above equilibrium.",
    "AMD_MTF": "Accumulation-Manipulation-Distribution multi-timeframe model capturing post-sweep expansion.",
    "ChochPullbackRetest": "Boss pattern: Strong High/Low rejection, CHoCH crossing last HL/LH, entry after pullback close to crossed level, SL beyond Strong extreme, TP Weak Low/High.",
    "ChochScalper": "Scalp variant of ChochPullbackRetest: reuses the exact Strong High/Low + EQH/EQL + CHoCH + pullback-retest logic with tighter, faster scalp defaults. Params: wing, eqh_tol_atr, close_tol_frac, min_leg_atr, expiry_bars, sl_buffer_atr.",
    "MTF_TrendBreakout": "Walk-forward verified Multi-Timeframe Trend Breakout: H4+D1 causal Dual-EMA trend alignment + CHOP(14) consolidation guard + Donchian expansion breakout + ATR stop. Designed for H1 with Close-only Trail 1R on Gold, BTC, FX, and Jump indices.",
    "LuxAlgoSMC": "LuxAlgo Smart Money Concepts: BOS/CHoCH on swing (or internal) structure, order-block retest entries, 0.272 stop buffer, liquidity-based take profit. Params: swings_length, lux_ob_retrace_level, sl_buffer_fib, min_sl_units, min_leg_units.",
}

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    # pandas-style boolean combination of comparison results
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}
_ALLOWED_CMPOPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_ALLOWED_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.invert}


class StrategyValidationError(ValueError):
    """Raised when a custom strategy definition is invalid."""


# ---------------------------------------------------------------------------
# Safe expression handling
# ---------------------------------------------------------------------------

def parse_expression(expr, allowed_names, what="expression"):
    """Parse an expression string and verify it only uses whitelisted syntax/names.

    Returns the AST node; raises StrategyValidationError on anything unsafe.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise StrategyValidationError(f"{what} must be a non-empty string")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise StrategyValidationError(f"{what} syntax error: {e.msg} in \"{expr}\"")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Constant)):
            if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
                raise StrategyValidationError(
                    f"{what}: only numeric constants allowed (got {node.value!r})")
        elif isinstance(node, ast.Name):
            if node.id not in allowed_names and node.id not in _ALLOWED_FUNCS:
                raise StrategyValidationError(
                    f"{what}: unknown name '{node.id}'. Allowed: swings high_0..{MAX_SWING_LOOKBACK}, "
                    f"low_0..{MAX_SWING_LOOKBACK}, is_high, is_low, plus params: "
                    f"{sorted(n for n in allowed_names if n not in _TOKEN_NAMES)}")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _ALLOWED_BINOPS:
                raise StrategyValidationError(f"{what}: operator not allowed")
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _ALLOWED_UNARY:
                raise StrategyValidationError(f"{what}: unary operator not allowed")
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                if type(op) not in _ALLOWED_CMPOPS:
                    raise StrategyValidationError(f"{what}: comparison operator not allowed")
        elif isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise StrategyValidationError(f"{what}: boolean operator not allowed")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise StrategyValidationError(
                    f"{what}: only abs/min/max/where functions allowed")
        elif isinstance(node, (ast.Load, ast.And, ast.Or, ast.Add, ast.Sub, ast.Mult, ast.Div,
                               ast.BitAnd, ast.BitOr, ast.BitXor,
                               ast.USub, ast.UAdd, ast.Not,
                               ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)):
            continue
        else:
            raise StrategyValidationError(
                f"{what}: unsupported syntax '{type(node).__name__}'")
    return tree


def _abs(x):
    return abs(x)


def _min(*args):
    if len(args) == 1:
        return pd.concat(args, axis=1).min(axis=1) if isinstance(args[0], pd.Series) else args[0]
    if any(isinstance(a, pd.Series) for a in args):
        return pd.concat(args, axis=1).min(axis=1)
    return min(args)


def _max(*args):
    if len(args) == 1:
        return pd.concat(args, axis=1).max(axis=1) if isinstance(args[0], pd.Series) else args[0]
    if any(isinstance(a, pd.Series) for a in args):
        return pd.concat(args, axis=1).max(axis=1)
    return max(args)


def _where(cond, a, b):
    if isinstance(cond, pd.Series):
        return pd.Series(np.where(cond.fillna(False), a, b), index=cond.index)
    return a if cond else b


_ALLOWED_FUNCS = {"abs": _abs, "min": _min, "max": _max, "where": _where}

_TOKEN_NAMES = {f"high_{k}" for k in range(MAX_SWING_LOOKBACK + 1)}
_TOKEN_NAMES |= {f"low_{k}" for k in range(MAX_SWING_LOOKBACK + 1)}
_TOKEN_NAMES |= {"is_high", "is_low"}


def eval_expression(tree, env):
    """Evaluate a parsed expression against env of pandas Series / scalars."""
    return _eval_node(tree.body, env)


def _eval_node(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _ALLOWED_BINOPS[type(node.op)](_eval_node(node.left, env), _eval_node(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return _ALLOWED_UNARY[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        result = None
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, env)
            part = _ALLOWED_CMPOPS[type(op)](left, right)
            result = part if result is None else (result & part)
            left = right
        return result
    if isinstance(node, ast.BoolOp):
        values = [_eval_node(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            out = values[0]
            for v in values[1:]:
                out = out & v
            return out
        out = values[0]
        for v in values[1:]:
            out = out | v
        return out
    if isinstance(node, ast.Call):
        args = [_eval_node(a, env) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise StrategyValidationError(f"Unsupported node during evaluation: {type(node).__name__}")


# ---------------------------------------------------------------------------
# Swing context
# ---------------------------------------------------------------------------

def build_swing_context(df):
    """Return (swing_frame, env) with high_k/low_k/is_high/is_low series.

    high_k is the k-th most recent confirmed swing high at each pivot row
    (high_0 = most recent, including the current row when it is a high).
    """
    if "Is_High" not in df.columns or "Is_Low" not in df.columns:
        raise StrategyValidationError(
            "Dataframe has no pivot columns (Is_High/Is_Low). Run detect_pivot_points first.")

    swing = df.loc[df["Is_High"].notna() | df["Is_Low"].notna()].copy()
    if swing.empty:
        return swing, {}

    env = {
        "is_high": swing["Is_High"].notna(),
        "is_low": swing["Is_Low"].notna(),
    }

    high_mask = swing["Is_High"].notna()
    low_mask = swing["Is_Low"].notna()
    high_vals = swing.loc[high_mask, "Is_High"].to_numpy(dtype=float)
    low_vals = swing.loc[low_mask, "Is_Low"].to_numpy(dtype=float)
    high_rank = high_mask.cumsum().to_numpy()  # highs seen up to & incl. row
    low_rank = low_mask.cumsum().to_numpy()

    def _series_from_rank(rank, vals, j):
        # k-th most recent value: vals[rank - 1 - j] when rank > j, else NaN
        idx = rank - 1 - j
        safe = np.clip(idx, 0, max(len(vals) - 1, 0))
        out = np.where(idx >= 0, vals[safe], np.nan)
        return pd.Series(out, index=swing.index)

    for k in range(MAX_SWING_LOOKBACK + 1):
        env[f"high_{k}"] = _series_from_rank(high_rank, high_vals, k)
        env[f"low_{k}"] = _series_from_rank(low_rank, low_vals, k)
    return swing, env


# ---------------------------------------------------------------------------
# Definition validation / persistence
# ---------------------------------------------------------------------------

def sanitize_name(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name or "")).strip("_")[:41]


def validate_definition(defn, check_signals=True):
    """Validate a strategy definition; returns a normalized copy."""
    if not isinstance(defn, dict):
        raise StrategyValidationError("Strategy definition must be an object")

    name = sanitize_name(defn.get("name"))
    if not name:
        raise StrategyValidationError("Strategy name is required")
    if not _NAME_RE.match(name):
        raise StrategyValidationError("Name may only contain letters, digits and underscores")
    if name in BUILTIN_STRATEGY_NAMES:
        raise StrategyValidationError(f"'{name}' is a built-in strategy name")

    out = {
        "name": name,
        "description": str(defn.get("description", ""))[:300],
        "direction": str(defn.get("direction", "both")).lower(),
        "params": [],
        "conditions": [],
        "entry": defn.get("entry"),
        "stop": defn.get("stop"),
    }
    if out["direction"] not in ("both", "long", "short"):
        raise StrategyValidationError("direction must be one of: both, long, short")

    params = defn.get("params", [])
    if not isinstance(params, list):
        raise StrategyValidationError("params must be a list")
    seen = set()
    for p in params:
        if not isinstance(p, dict):
            raise StrategyValidationError("Each param must be an object")
        key = str(p.get("key", "")).strip()
        if not _NAME_RE.match(key):
            raise StrategyValidationError(f"Invalid param key: '{key}'")
        if key in _TOKEN_NAMES or key in ("where", "abs", "min", "max"):
            raise StrategyValidationError(f"Param name '{key}' is reserved")
        if key in seen:
            raise StrategyValidationError(f"Duplicate param key: '{key}'")
        seen.add(key)
        try:
            default = float(p.get("default", 0))
            lo = float(p.get("min", 0))
            hi = float(p.get("max", 1))
        except (TypeError, ValueError):
            raise StrategyValidationError(f"Param '{key}': default/min/max must be numbers")
        if lo >= hi:
            raise StrategyValidationError(f"Param '{key}': min must be < max")
        if not (lo <= default <= hi):
            raise StrategyValidationError(
                f"Param '{key}': default {default} outside bounds [{lo}, {hi}]")
        out["params"].append({"key": key, "default": default, "min": lo, "max": hi})

    conditions = defn.get("conditions", [])
    if not isinstance(conditions, list) or not conditions:
        raise StrategyValidationError("At least one condition is required")
    for c in conditions:
        if not isinstance(c, str) or not c.strip():
            raise StrategyValidationError("Conditions must be non-empty strings")
        out["conditions"].append(c.strip())

    allowed_names = set(_TOKEN_NAMES) | seen
    for c in out["conditions"]:
        parse_expression(c, allowed_names, what=f"Condition \"{c}\"")
    parse_expression(out["entry"], allowed_names, what="Entry expression")
    parse_expression(out["stop"], allowed_names, what="Stop expression")

    if check_signals:
        generate_signals(out, _synthetic_df(), rr=2.0)
    return out


def list_custom_strategies():
    """All saved custom strategy definitions, sorted by name."""
    defs = []
    if not os.path.isdir(CUSTOM_STRATEGIES_DIR):
        return defs
    for fn in sorted(os.listdir(CUSTOM_STRATEGIES_DIR)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(CUSTOM_STRATEGIES_DIR, fn), "r", encoding="utf-8") as f:
                defn = json.load(f)
            if isinstance(defn, dict) and defn.get("name"):
                defn["custom"] = True
                defs.append(defn)
        except (json.JSONDecodeError, OSError):
            continue
    defs.sort(key=lambda d: d["name"].lower())
    return defs


def get_custom_strategy(name):
    for defn in list_custom_strategies():
        if defn["name"] == name:
            return defn
    return None


def save_custom_strategy(defn):
    normalized = validate_definition(defn)
    path = os.path.join(CUSTOM_STRATEGIES_DIR, f"{normalized['name']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2)
    return normalized


def delete_custom_strategy(name):
    name = sanitize_name(name)
    path = os.path.join(CUSTOM_STRATEGIES_DIR, f"{name}.json")
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def merge_params(defn, params=None):
    merged = {p["key"]: p["default"] for p in defn.get("params", [])}
    if params:
        for k, v in params.items():
            if k in merged:
                try:
                    merged[k] = float(v)
                except (TypeError, ValueError):
                    continue
    return merged


def generate_signals(defn, df, rr=2.0, params=None):
    """Generate a signal DataFrame matching the built-in Strategy contract:
    columns Occurence / Entry / Stop_Loss / Take_Profit / Risk_to_Reward_Ratio.
    """
    rr = float(rr)
    swing, env = build_swing_context(df)
    if swing.empty:
        return pd.DataFrame(columns=["Occurence", "Entry", "Stop_Loss",
                                     "Take_Profit", "Risk_to_Reward_Ratio"])

    env = dict(env)
    env.update(merge_params(defn, params))

    try:
        mask = None
        for cond in defn["conditions"]:
            tree = parse_expression(cond, env.keys(), what=f"Condition \"{cond}\"")
            result = eval_expression(tree, env)
            if isinstance(result, pd.Series):
                result = result.fillna(False).astype(bool)
            else:
                result = pd.Series(bool(result), index=swing.index)
            mask = result if mask is None else (mask & result)

        entry_tree = parse_expression(defn["entry"], env.keys(), what="Entry expression")
        stop_tree = parse_expression(defn["stop"], env.keys(), what="Stop expression")
        entry = pd.to_numeric(eval_expression(entry_tree, env), errors="coerce")
        stop = pd.to_numeric(eval_expression(stop_tree, env), errors="coerce")
    except StrategyValidationError:
        raise
    except Exception as e:
        raise StrategyValidationError(f"Failed to evaluate strategy: {e}")

    if not isinstance(entry, pd.Series):
        entry = pd.Series(entry, index=swing.index)
    if not isinstance(stop, pd.Series):
        stop = pd.Series(stop, index=swing.index)

    signals = pd.DataFrame({
        "Entry": entry,
        "Stop_Loss": stop,
    }, index=swing.index)
    signals["Risk"] = (signals["Entry"] - signals["Stop_Loss"]).abs()
    signals = signals[mask.reindex(signals.index).fillna(False).astype(bool)]
    signals = signals.replace([np.inf, -np.inf], np.nan).dropna()

    # Risk must be strictly positive; direction implied by stop vs entry
    signals = signals[signals["Risk"] > 0]
    direction = defn.get("direction", "both")
    if direction == "long":
        signals = signals[signals["Stop_Loss"] < signals["Entry"]]
    elif direction == "short":
        signals = signals[signals["Stop_Loss"] > signals["Entry"]]

    if signals.empty:
        return pd.DataFrame(columns=["Occurence", "Entry", "Stop_Loss",
                                     "Take_Profit", "Risk_to_Reward_Ratio"])

    is_buy = signals["Stop_Loss"] < signals["Entry"]
    take_profit = np.where(
        is_buy,
        signals["Entry"] + (signals["Entry"] - signals["Stop_Loss"]) * rr,
        signals["Entry"] - (signals["Stop_Loss"] - signals["Entry"]) * rr,
    )

    plot_df = pd.DataFrame({
        "Occurence": signals.index,
        "Entry": signals["Entry"].astype(float),
        "Stop_Loss": signals["Stop_Loss"].astype(float),
        "Take_Profit": take_profit,
        "Risk_to_Reward_Ratio": rr,
    })
    plot_df.reset_index(drop=True, inplace=True)
    return plot_df


def get_strategy_params_for(strategy_name, symbol, timeframe=None):
    """Optimized params for a custom strategy from currency/settings.json."""
    try:
        from currency.settings import load_settings
        cfg = load_settings()
        for key in ([f"{symbol}_{timeframe}", symbol] if timeframe else [symbol]):
            entry = cfg.get(key, {})
            if isinstance(entry, dict):
                sp = entry.get("strategy_params", {})
                defn = get_custom_strategy(strategy_name)
                if defn and sp:
                    valid = {p["key"] for p in defn.get("params", [])}
                    return {k: v for k, v in sp.items() if k in valid}
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Chart-driven builder context
# ---------------------------------------------------------------------------

def chart_context(symbol, timeframe, pivot_settings=None, max_rows=6000, max_pivots=400):
    """Candles + swing-role table for the visual strategy builder.

    Returns the last ``max_rows`` candles and, for the final ``max_pivots``
    pivots, the exact high_k/low_k values the expression engine would see at
    that row (via build_swing_context), so what the user clicks on the chart
    is what the strategy evaluates. Both long/short directions are exposed:
    mirrored expressions swap highs and lows, so a bear pattern crafted at a
    swing low row can also be previewed as a bull pattern at swing highs.
    """
    import numpy as np  # local import: only needed for this optional endpoint

    df = _load_history(symbol, timeframe)
    if df is None:
        raise StrategyValidationError(
            f"No local history data for {symbol} {timeframe}. Run a backtest first to download it.")

    from currency.settings import normalize_pivot_params
    raw_po = pivot_settings.get("polyorder", 6) if pivot_settings else 6
    raw_wl = pivot_settings.get("window_length", 7) if pivot_settings else 7
    raw_od = pivot_settings.get("order", 5) if pivot_settings else 5
    polyorder, window_length, order = normalize_pivot_params(raw_po, raw_wl, raw_od)

    try:
        from scipy.signal import argrelextrema, savgol_filter
        close = df["Close"].to_numpy(dtype=float)
        smoothed = savgol_filter(close, window_length, polyorder)
        # Causal confirmation delay: pivot at bar t is knowable only at
        # t + order + window_length//2 (savgol + extrema lookahead).
        lag = int(order) + int(window_length) // 2
        highs = argrelextrema(smoothed, np.greater, mode="clip", order=order)[0]
        lows = argrelextrema(smoothed, np.less, mode="clip", order=order)[0]
        df = df.copy()
        df["smoothed_close"] = smoothed
        n = len(df)
        idx_str = df.index.astype(str).to_numpy()
        for src, col, price_col in ((highs, "Is_High", "High"), (lows, "Is_Low", "Low")):
            vals = np.full(n, np.nan, dtype=np.float64)
            times = np.full(n, None, dtype=object)
            if len(src):
                valid = src[(src + lag) < n]
                j = valid + lag
                vals[j] = df[price_col].to_numpy(dtype=np.float64)[valid]
                times[j] = idx_str[valid]
            df[col] = vals
            df[f"{col}_Time"] = times
    except Exception as e:
        raise StrategyValidationError(f"Pivot detection failed: {e}")

    swing, env = build_swing_context(df)
    if swing.empty:
        return {"candles": [], "pivots": [], "truncated": False}

    pivot_rows = swing.iloc[-max_pivots:]

    pivots = []
    for idx, row in pivot_rows.iterrows():
        is_high = bool(pd.notna(row.get("Is_High")))
        is_low = bool(pd.notna(row.get("Is_Low")))
        roles = {}
        for k in range(MAX_SWING_LOOKBACK + 1):
            hv = env[f"high_{k}"].loc[idx]
            lv = env[f"low_{k}"].loc[idx]
            if pd.notna(hv):
                roles[f"high_{k}"] = float(hv)
            if pd.notna(lv):
                roles[f"low_{k}"] = float(lv)
        # Display marker on the ACTUAL pivot candle (not the lagged confirmation bar)
        t_col = "Is_High_Time" if is_high else "Is_Low_Time"
        real_time = str(row[t_col]) if (t_col in row and pd.notna(row[t_col])) else str(idx)
        pivots.append({
            "time": real_time,
            "confirm_time": str(idx),
            "price": float(row["Is_High"] if is_high else row["Is_Low"]),
            "type": "high" if is_high else ("low" if is_low else "both"),
            "roles": roles,
        })

    candles = df.iloc[-max_rows:][["Open", "High", "Low", "Close"]].copy()
    candle_list = []
    for idx, row in candles.iterrows():
        candle_list.append({
            "time": str(idx),
            "open": float(row["Open"]), "high": float(row["High"]),
            "low": float(row["Low"]), "close": float(row["Close"]),
        })

    return {
        "candles": candle_list,
        "pivots": pivots,
        "truncated": len(df) > max_rows,
        "total_pivots": int((swing["Is_High"].notna() | swing["Is_Low"].notna()).sum()),
    }


def _load_history(symbol, timeframe):
    """Load OHLCV history for a symbol/timeframe from history_data."""
    history_dir = os.path.join(os.path.dirname(CUSTOM_STRATEGIES_DIR), "history_data")
    for cand in (f"{symbol}_data_{timeframe}.csv",
                 f"{symbol.replace(' Index', '')}_data_{timeframe}.csv"):
        path = os.path.join(history_dir, cand)
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            col_map = {c.lower(): c for c in df.columns}
            time_col = col_map.get("time", "time")
            df[time_col] = pd.to_datetime(df[time_col])
            df.set_index(time_col, inplace=True)
            rename = {
                col_map.get("open", "open"): "Open",
                col_map.get("high", "high"): "High",
                col_map.get("low", "low"): "Low",
                col_map.get("close", "close"): "Close",
            }
            df.rename(columns=rename, inplace=True)
            return df[["Open", "High", "Low", "Close"]]
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Optimizer registration
# ---------------------------------------------------------------------------

def register_with_optimizer():
    """Expose custom strategies (and their param bounds) to the Bayesian
    parameter optimizer so they can be optimized like built-ins."""
    from currency.modules import param_optimizer as po

    for defn in list_custom_strategies():
        name = defn["name"]
        defaults = {p["key"]: p["default"] for p in defn.get("params", [])}
        bounds = {p["key"]: (p["min"], p["max"]) for p in defn.get("params", [])}
        if not defaults:
            # Strategies without params still need a valid empty entry for
            # single-strategy optimization (zero-dim param space).
            defaults = {"__unused__": 1.0}
            bounds = {"__unused__": (1.0, 1.0)}
        po.STRATEGY_PARAM_DEFAULTS[name] = defaults
        po.STRATEGY_PARAM_BOUNDS[name] = bounds
        po.STRATEGY_PARAM_KEYS[name] = list(bounds.keys())
        po.STRATEGY_PARAM_NDIMS[name] = len(bounds)
        if name not in po.STRATEGIES:
            po.STRATEGIES.append(name)


def builtin_metadata():
    """Metadata for built-in strategies for the UI (read-only + optimizable)."""
    from currency.modules.param_optimizer import (
        STRATEGY_PARAM_DEFAULTS, STRATEGY_PARAM_BOUNDS, BUILTIN_STRATEGIES,
    )
    from currency.modules.strategy_registry import (
        is_market_entry_strategy, uses_savgol_pivots,
    )
    extra_choices = {
        "MTF_TrendBreakout": [
            {"key": "sl_mode", "default": "atr", "choices": ["atr", "swing", "donchian"]},
        ],
    }
    out = []
    for name in BUILTIN_STRATEGIES:
        params = []
        for key, default in STRATEGY_PARAM_DEFAULTS.get(name, {}).items():
            lo, hi = STRATEGY_PARAM_BOUNDS.get(name, {}).get(key, (default, default))
            params.append({"key": key, "default": default, "min": lo, "max": hi})
        for cp in extra_choices.get(name, []):
            params.append(cp)
        out.append({
            "name": name,
            "description": BUILTIN_DESCRIPTIONS.get(name, ""),
            "params": params,
            "custom": False,
            "market_entry": is_market_entry_strategy(name),
            "uses_savgol": uses_savgol_pivots(name),
        })
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _synthetic_df(n=400, seed=7):
    """Small synthetic OHLC dataset with pivots, used for validation."""
    rng = np.random.RandomState(seed)
    price = 1.0 + np.cumsum(rng.normal(0, 0.005, n))
    df = pd.DataFrame({
        "Open": price + rng.normal(0, 0.0005, n),
        "High": price + np.abs(rng.normal(0, 0.001, n)),
        "Low": price - np.abs(rng.normal(0, 0.001, n)),
        "Close": price,
        "Volume": rng.randint(1, 100, n),
    }, index=pd.date_range("2026-01-01", periods=n, freq="5min"))
    try:
        from scipy.signal import argrelextrema, savgol_filter
        smoothed = savgol_filter(df["Close"].to_numpy(), 11, 3)
        df["smoothed_close"] = smoothed
        highs = argrelextrema(smoothed, np.greater, mode="clip", order=3)[0]
        lows = argrelextrema(smoothed, np.less, mode="clip", order=3)[0]
        for src, col, pc in ((highs, "Is_High", "High"), (lows, "Is_Low", "Low")):
            for i in src:
                j = i + 3 + 11 // 2
                if j < len(df):
                    df.loc[df.index[j], col] = df[pc].iloc[i]
    except Exception:
        # crude fallback: alternating local extremes
        for i in range(2, n - 2, 4):
            if i % 8 < 4:
                df.iloc[i, df.columns.get_loc("Is_High")] = df["High"].iloc[i]
            else:
                df.iloc[i, df.columns.get_loc("Is_Low")] = df["Low"].iloc[i]
    return df
