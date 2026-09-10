"""E2E check of the Strategy Lab API against a running run_web.py server."""
import json
import time
import urllib.request

BASE = "http://localhost:5000"


def call(method, path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}


def wait_status(path, timeout=600):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        _, d = call("GET", path)
        last = d
        if d.get("status") in ("finished", "error"):
            return d
        time.sleep(2)
    return last


failures = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(name)


# 1. list strategies
st, data = call("GET", "/api/strategies")
check("GET /api/strategies", st == 200 and len(data["builtin"]) == 6 and any(
    c["name"] == "OB_Retest_Example" for c in data["custom"]))

# 2. settings round trip
st, settings = call("GET", "/api/settings")
check("GET /api/settings", st == 200 and isinstance(settings, dict) and len(settings) > 5)

# 3. create custom strategy
defn = {
    "name": "E2E_Test_Strat",
    "description": "e2e",
    "direction": "both",
    "params": [{"key": "min_expansion_ratio", "default": 0.2, "min": 0.0, "max": 0.5},
               {"key": "ob_retrace_level", "default": 0.9, "min": 0.5, "max": 1.0},
               {"key": "sl_fib", "default": 0.2, "min": 0.05, "max": 0.5}],
    "conditions": ["is_high & (high_0 > high_1) & ((high_0 - high_1) >= min_expansion_ratio * (high_1 - low_0))"],
    "entry": "high_0 - ob_retrace_level * (high_0 - low_0)",
    "stop": "low_0 - sl_fib * (high_0 - low_0)",
}
st, data = call("POST", "/api/strategies", defn)
check("POST /api/strategies (create)", st == 200 and data.get("status") == "saved")

# 4. update it
defn["description"] = "e2e updated"
st, data = call("POST", "/api/strategies", defn)
check("POST /api/strategies (update)", st == 200 and data["strategy"]["description"] == "e2e updated")

# 5. validation rejection
bad = dict(defn)
bad["name"] = "Bad_Strat"
bad["entry"] = "__import__('os').system('id')"
st, data = call("POST", "/api/strategies", bad)
check("POST /api/strategies (reject injection)", st == 400, f"status={st} body={json.dumps(data)[:120]}")

# 6. quick test on local data
st, data = call("POST", "/api/strategies/test", {
    "name": "OB_Retest_Example", "symbol": "Volatility 100 Index",
    "timeframe": "M5", "rr": 5.0})
check("POST /api/strategies/test (saved strat)", st == 200 and data.get("signals", 0) > 0,
      json.dumps(data)[:200])
print(f"      test -> signals={data.get('signals')} trades={data.get('wins', 0) + data.get('losses', 0)} "
      f"wr={data.get('winRate')}% profit={data.get('netProfit')}")

# 7. test unsaved def via editor payload
st, data = call("POST", "/api/strategies/test", {
    "strategy": defn, "symbol": "Volatility 100 Index", "timeframe": "M5", "rr": 5.0})
check("POST /api/strategies/test (unsaved def)", st == 200 and "signals" in data,
      json.dumps(data)[:200])

# 8. full backtest with the custom strategy
st, data = call("POST", "/api/run-backtest", {
    "symbols": "Volatility 100 Index", "timeframe": "M5",
    "strategy": "E2E_Test_Strat", "initial_balance": 1000.0,
    "risk_amount": 25.0, "risk_type": "fixed", "rr": 5.0,
    "direction": "Both", "mode": "backtest"})
check("POST /api/run-backtest (custom strategy)", st == 200 and data.get("status") == "started")
res = wait_status("/api/backtest-logs?since=0", timeout=300)
check("backtest finished", res and res.get("status") == "finished",
      (res or {}).get("status", "timeout"))
print("      backtest result info:", json.dumps((res or {}).get("result", {})))
st, summary = call("GET", "/api/backtests")
match = [b for b in summary if b["symbol"] == "Volatility 100 Index" and b["timeframe"] == "M5"]
check("backtest produced results file", bool(match))

# 9. optimizer run (short)
st, data = call("POST", "/api/optimize", {
    "symbol": "Volatility 100 Index", "timeframe": "M5",
    "start_date": "2026-07-01", "end_date": "2026-08-31",
    "iterations": 8, "strategies": ["E2E_Test_Strat"], "rr": 5.0})
check("POST /api/optimize (custom strategy)", st == 200 and data.get("status") == "started")
res = wait_status("/api/optimize-logs?since=0", timeout=600)
check("optimizer finished", res and res.get("status") == "finished",
      (res or {}).get("status", "timeout"))
best = (res or {}).get("result", {}).get("best")
print("      optimizer best:", json.dumps(best))
check("optimizer best has strategy_params", bool(best and best.get("strategy_params")))

# 10. opt history
st, hist = call("GET", "/api/opt-history")
check("GET /api/opt-history", st == 200 and len(hist) > 0 and hist[0]["symbol"] == "Volatility 100 Index")

# 11. settings were updated by optimizer
st, settings = call("GET", "/api/settings")
v = settings.get("Volatility 100 Index_M5", {}).get("strategy_params", {})
check("optimizer wrote strategy_params to settings", "min_expansion_ratio" in str(v))

# 12. delete strategy + cleanup opt history entry
st, data = call("POST", "/api/strategies/delete", {"name": "E2E_Test_Strat"})
check("POST /api/strategies/delete", st == 200)
if hist:
    st, _ = call("POST", "/api/opt-history/delete", {"id": hist[0]["id"]})
    check("POST /api/opt-history/delete", st == 200)

print()
if failures:
    print("FAILURES:", failures)
    raise SystemExit(1)
print("ALL E2E CHECKS PASSED")
