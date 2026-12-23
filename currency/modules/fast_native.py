"""High-speed native execution engine for backtesting and Genetic Optimization.

Backend priority (automatic):
  1. ``rust_dll``   — prebuilt ``fast_engine/target/release/fast_engine.dll`` via ctypes
  2. ``numba_llvm`` — native LLVM machine code with multi-core ``prange`` & disk cache
  3. ``numpy``      — pure NumPy fallback (always available)
"""
import ctypes
import os
import numpy as np

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DLL_PATH = os.path.join(_BASE_DIR, "fast_engine", "target", "release", "fast_engine.dll")

_rust_lib = None
if os.path.exists(_DLL_PATH):
    try:
        _lib = ctypes.CDLL(_DLL_PATH)
        _f64_p = ctypes.POINTER(ctypes.c_double)
        _i64_p = ctypes.POINTER(ctypes.c_int64)
        _i8_p = ctypes.POINTER(ctypes.c_int8)
        _u8_p = ctypes.POINTER(ctypes.c_uint8)

        _lib.simulate_backtest.argtypes = [
            _f64_p, _f64_p, _f64_p, ctypes.c_size_t,
            _i64_p, _f64_p, _f64_p, _f64_p, ctypes.c_size_t,
            _i8_p, _u8_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
            ctypes.c_uint8, ctypes.c_uint8,
            _i64_p, _i64_p, _i64_p, _f64_p, _f64_p,
        ]
        _lib.compute_structure_trend.argtypes = [
            _f64_p, _f64_p, ctypes.c_size_t, ctypes.c_size_t, _i8_p,
        ]
        _lib.compute_consolidation_mask.argtypes = [
            _f64_p, _f64_p, _f64_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_double, _u8_p,
        ]
        _lib.eval_choch_batch.argtypes = [
            _f64_p, _f64_p, _f64_p, _f64_p, _f64_p, ctypes.c_size_t,
            _u8_p, _f64_p, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_size_t, ctypes.c_uint8, _f64_p,
        ]
        _rust_lib = _lib
    except (OSError, AttributeError):
        _rust_lib = None

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco

    def prange(*args):
        return range(*args)


def get_backend_name():
    if _rust_lib is not None:
        return "rust_dll"
    if _HAS_NUMBA:
        return "numba_llvm"
    return "numpy"


# ---------------------------------------------------------------------------
# Numba LLVM / Pure-Python Native Kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _nb_swings(high, low, wing):
    n = high.shape[0]
    if wing <= 0 or n < 2 * wing + 1:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
        )
    max_cap = 2 * (n - 2 * wing)
    pos_arr = np.empty(max_cap, dtype=np.int64)
    val_arr = np.empty(max_cap, dtype=np.float64)
    kind_arr = np.empty(max_cap, dtype=np.int8)  # 1 = H, -1 = L
    cnt = 0

    for i in range(wing, n - wing):
        ch = high[i]
        is_h = True
        for j in range(i - wing, i):
            if not (ch > high[j]):
                is_h = False
                break
        if is_h:
            for j in range(i + 1, i + wing + 1):
                if not (ch >= high[j]):
                    is_h = False
                    break
        if is_h:
            pos_arr[cnt] = i + wing
            val_arr[cnt] = ch
            kind_arr[cnt] = 1
            cnt += 1

        cl = low[i]
        is_l = True
        for j in range(i - wing, i):
            if not (cl < low[j]):
                is_l = False
                break
        if is_l:
            for j in range(i + 1, i + wing + 1):
                if not (cl <= low[j]):
                    is_l = False
                    break
        if is_l:
            pos_arr[cnt] = i + wing
            val_arr[cnt] = cl
            kind_arr[cnt] = -1
            cnt += 1

    return pos_arr[:cnt], val_arr[:cnt], kind_arr[:cnt]


@njit(cache=True)
def _nb_structure_trend(high, low, wing):
    n = high.shape[0]
    trend = np.zeros(n, dtype=np.int8)
    if wing <= 0 or n < 2 * wing + 1:
        return trend
    s_pos, s_val, s_kind = _nb_swings(high, low, wing)
    n_sw = s_pos.shape[0]
    has_h1 = False
    has_h2 = False
    has_l1 = False
    has_l2 = False
    h1 = h2 = l1 = l2 = 0.0
    sw_i = 0
    cur = np.int8(0)

    for bar in range(n):
        updated = False
        while sw_i < n_sw and s_pos[sw_i] <= bar:
            v = s_val[sw_i]
            if s_kind[sw_i] == 1:
                if has_h1:
                    h2 = h1
                    has_h2 = True
                h1 = v
                has_h1 = True
            else:
                if has_l1:
                    l2 = l1
                    has_l2 = True
                l1 = v
                has_l1 = True
            sw_i += 1
            updated = True
        if updated and has_h1 and has_h2 and has_l1 and has_l2:
            if h1 > h2 and l1 > l2:
                cur = np.int8(1)
            elif h1 < h2 and l1 < l2:
                cur = np.int8(-1)
            else:
                cur = np.int8(0)
        trend[bar] = cur
    return trend


@njit(cache=True)
def _nb_atr(high, low, close, period):
    n = high.shape[0]
    atr = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or period <= 0:
        return atr
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))
    s = 0.0
    for i in range(n):
        s += tr[i]
        if i >= period:
            s -= tr[i - period]
        if i + 1 >= period:
            atr[i] = s / period
    return atr


@njit(cache=True)
def _nb_consolidation_mask(high, low, close, period, max_chop):
    n = high.shape[0]
    mask = np.zeros(n, dtype=np.uint8)
    p = max(2, period)
    if n < p + 1:
        return mask
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))
    denom = np.log10(float(p))
    tr_sum = 0.0
    for i in range(n):
        tr_sum += tr[i]
        if i >= p:
            tr_sum -= tr[i - p]
        if i + 1 >= p:
            start = i + 1 - p
            hi = high[start]
            lo = low[start]
            for j in range(start + 1, i + 1):
                if high[j] > hi:
                    hi = high[j]
                if low[j] < lo:
                    lo = low[j]
            span = hi - lo
            if span <= 1e-12:
                mask[i] = 1
            elif tr_sum > 0.0:
                ratio = tr_sum / span
                if ratio < 1.0:
                    ratio = 1.0
                chop = 100.0 * np.log10(ratio) / denom
                if chop >= max_chop:
                    mask[i] = 1
    return mask


@njit(cache=True)
def _nb_simulate_backtest(
    high, low, spread,
    occ_locs, entries, sls, tps,
    has_trend, trend_arr,
    has_cons, cons_mask,
    initial_balance, risk_amount, min_stop_dist, max_pending_bars,
    market_entry, allow_tight_sl,
):
    n_bars = high.shape[0]
    n_trades = occ_locs.shape[0]
    balance = initial_balance
    peak = initial_balance
    max_dd = 0.0
    wins = 0
    losses = 0
    neither = 0

    for idx in range(n_trades):
        occ = occ_locs[idx]
        if occ < 0 or occ >= n_bars:
            neither += 1
            continue
        entry = entries[idx]
        sl = sls[idx]
        tp = tps[idx]
        is_buy = sl < entry
        entry_sp = spread[occ] if occ < spread.shape[0] else 0.0

        if market_entry and is_buy and entry_sp > 0.0:
            entry = entry + entry_sp

        sl_dist = (entry - sl) if is_buy else (sl - entry)
        if sl_dist <= 0.0:
            continue
        if (not allow_tight_sl) and sl_dist < min_stop_dist:
            continue
        if (not is_buy) and entry_sp > 0.0 and sl_dist <= entry_sp:
            continue

        if has_trend:
            bias = trend_arr[occ]
            if (is_buy and bias != 1) or ((not is_buy) and bias != -1):
                continue
        if has_cons and cons_mask[occ] != 0:
            continue

        if market_entry:
            start_bar = occ
            skip_same_bar_tp = False
        else:
            search_start = occ + 1
            search_end = n_bars
            if max_pending_bars > 0 and search_start + max_pending_bars < search_end:
                search_end = search_start + max_pending_bars
            fill_bar = -1
            invalidated = False
            for k in range(search_start, search_end):
                sp = spread[k]
                filled = ((low[k] + sp) <= entry) if is_buy else (high[k] >= entry)
                if filled:
                    fill_bar = k
                    break
                hit_sl_pre = (low[k] <= sl) if is_buy else ((high[k] + sp) >= sl)
                if hit_sl_pre:
                    invalidated = True
                    break
            if invalidated or fill_bar < 0:
                neither += 1
                continue
            start_bar = fill_bar
            skip_same_bar_tp = True

        outcome = 0  # -1 loss, 1 win, 0 neither
        for k in range(start_bar, n_bars):
            sp = spread[k]
            hit_sl = (low[k] <= sl) if is_buy else ((high[k] + sp) >= sl)
            if skip_same_bar_tp and k == start_bar:
                hit_tp = False
            else:
                hit_tp = (high[k] >= tp) if is_buy else ((low[k] + sp) <= tp)
            if hit_sl:
                outcome = -1
                break
            if hit_tp:
                outcome = 1
                break

        if outcome == -1:
            balance -= risk_amount
            losses += 1
        elif outcome == 1:
            denom = abs(entry - sl)
            if denom < 1e-12:
                denom = 1e-12
            actual_rr = abs(tp - entry) / denom
            balance += risk_amount * actual_rr
            wins += 1
        else:
            neither += 1

        if balance > peak:
            peak = balance
        dd = peak - balance
        if dd > max_dd:
            max_dd = dd

    return wins, losses, neither, balance, max_dd


@njit(cache=True)
def _nb_find_choch_one_side(
    o, h, l, c, atr,
    wing, eqh_tol_atr, eqh_lookback_swings,
    close_tol_frac, min_leg_atr, expiry_bars,
    sl_buffer_atr, weak_lookback_bars, rr,
    is_buy_side,
    out_occ, out_entry, out_sl, out_tp, out_offset,
):
    n = o.shape[0]
    if n < 25 or n < 2 * wing + 5:
        return out_offset

    s_pos, s_val, s_kind = _nb_swings(h, l, wing)
    n_sw = s_pos.shape[0]
    sh_pos = np.empty(n_sw, dtype=np.int64)
    sh_val = np.empty(n_sw, dtype=np.float64)
    sl_pos = np.empty(n_sw, dtype=np.int64)
    sl_val = np.empty(n_sw, dtype=np.float64)
    n_sh = 0
    n_sl = 0
    for idx in range(n_sw):
        if s_kind[idx] == 1:
            sh_pos[n_sh] = s_pos[idx]
            sh_val[n_sh] = s_val[idx]
            n_sh += 1
        else:
            sl_pos[n_sl] = s_pos[idx]
            sl_val[n_sl] = s_val[idx]
            n_sl += 1

    if n_sh < 2 or n_sl < 2:
        return out_offset

    used_strong = np.zeros(n, dtype=np.uint8)
    kh_ptr = 0
    kl_ptr = 0

    has_setup = False
    s_strong = 0.0
    s_prev_high = 0.0
    s_crossed = 0.0
    s_choch_pos = 0
    s_weak = 0.0
    s_tol = 0.0
    s_post_low = 0.0
    s_leg_done = False
    s_pull_high = -1e308
    s_pull_pos = 0
    s_close_enough = False
    cap = out_occ.shape[0]

    for i in range(20, n - 1):
        cur_atr = atr[i]
        if not (cur_atr > 0.0):
            continue

        if has_setup:
            if i - s_choch_pos > expiry_bars:
                has_setup = False
            elif c[i] > s_crossed + s_tol:
                has_setup = False
            else:
                if l[i] < s_post_low:
                    s_post_low = l[i]
                if s_post_low <= s_crossed - min_leg_atr * cur_atr:
                    s_leg_done = True
                if s_leg_done:
                    if h[i] > s_pull_high:
                        s_pull_high = h[i]
                        s_pull_pos = i
                    if s_pull_high >= s_crossed - s_tol:
                        s_close_enough = True
                    if s_close_enough and i > s_pull_pos and c[i] < o[i] and c[i] < l[i - 1]:
                        entry = o[i + 1]
                        stop = s_prev_high + sl_buffer_atr * cur_atr
                        risk = stop - entry
                        if risk > 0.0 and s_weak < entry and out_offset < cap:
                            tp = (entry - risk * rr) if rr > 0.0 else s_weak
                            if is_buy_side:
                                out_occ[out_offset] = i + 1
                                out_entry[out_offset] = -entry
                                out_sl[out_offset] = -stop
                                out_tp[out_offset] = -tp
                            else:
                                out_occ[out_offset] = i + 1
                                out_entry[out_offset] = entry
                                out_sl[out_offset] = stop
                                out_tp[out_offset] = tp
                            out_offset += 1
                        has_setup = False
                        continue
            if has_setup:
                continue

        while kh_ptr < n_sh and sh_pos[kh_ptr] <= i:
            kh_ptr += 1
        while kl_ptr < n_sl and sl_pos[kl_ptr] <= i:
            kl_ptr += 1
        if kh_ptr < 2 or kl_ptr < 2:
            continue

        kh = kh_ptr - 1
        kl = kl_ptr - 1
        strong_pos = sh_pos[kh]
        strong = sh_val[kh]
        prev_high = sh_val[kh - 1]
        crossed_pos = sl_pos[kl]
        crossed = sl_val[kl]
        prev_low = sl_val[kl - 1]

        if used_strong[strong_pos] != 0:
            continue
        if not (strong > prev_high and crossed > prev_low):
            continue
        if crossed_pos > strong_pos:
            continue
        if not (c[i - 1] >= crossed and crossed > c[i]):
            continue

        eqh_start = kh - eqh_lookback_swings
        if eqh_start < 0:
            eqh_start = 0
        has_eqh = False
        eqh_floor = strong - eqh_tol_atr * cur_atr
        for q in range(eqh_start, kh):
            v = sh_val[q]
            if v >= eqh_floor and v < strong:
                has_eqh = True
                break
        if not has_eqh:
            continue

        strong_bar = strong_pos - wing
        max_c = c[strong_bar]
        for q in range(strong_bar + 1, i + 1):
            if c[q] > max_c:
                max_c = c[q]
        if max_c > strong:
            continue

        lo_start = i - weak_lookback_bars
        if lo_start < 0:
            lo_start = 0
        weak = l[lo_start]
        for q in range(lo_start + 1, strong_bar + 1):
            if l[q] < weak:
                weak = l[q]
        if not (weak < crossed):
            continue

        used_strong[strong_pos] = 1
        has_setup = True
        s_strong = strong
        s_prev_high = prev_high
        s_crossed = crossed
        s_choch_pos = i
        s_weak = weak
        s_tol = close_tol_frac * (strong - crossed)
        s_post_low = l[i]
        s_leg_done = False
        s_pull_high = -1e308
        s_pull_pos = i
        s_close_enough = False

    return out_offset


@njit(parallel=True, cache=True)
def _nb_eval_choch_batch(
    o, h, l, c, spread,
    has_cons, cons_mask,
    params_mat,  # shape (N, 7): [wing, eqh_tol_atr, close_tol_frac, min_leg_atr, expiry_bars, sl_buffer_atr, trend_wing]
    trend_wings_keys,  # shape (K,) int64
    trend_matrix,      # shape (K, n_bars) int8
    rr, initial_balance, risk_amount, min_stop_dist, weak_lookback_bars, allow_tight_sl,
):
    n_cand = params_mat.shape[0]
    n_bars = o.shape[0]
    out = np.zeros((n_cand, 5), dtype=np.float64)

    atr = _nb_atr(h, l, c, 14)
    inv_o = -o
    inv_h = -l
    inv_l = -h
    inv_c = -c
    empty_trend = np.zeros(1, dtype=np.int8)
    n_tw = trend_wings_keys.shape[0]

    for idx in prange(n_cand):
        wing = int(round(params_mat[idx, 0]))
        if wing < 1:
            wing = 1
        elif wing > 20:
            wing = 20
        eqh_tol = max(0.05, params_mat[idx, 1])
        close_tol = min(0.95, max(0.01, params_mat[idx, 2]))
        min_leg = max(0.0, params_mat[idx, 3])
        expiry = int(round(params_mat[idx, 4]))
        if expiry < 2:
            expiry = 2
        elif expiry > 200:
            expiry = 200
        sl_buf = max(0.0, params_mat[idx, 5])
        tw = int(round(params_mat[idx, 6]))

        has_trend = False
        tw_row = -1
        if tw > 0:
            for k in range(n_tw):
                if trend_wings_keys[k] == tw:
                    tw_row = k
                    has_trend = True
                    break

        cap = max(64, n_bars // 4)
        occ_buf = np.empty(cap, dtype=np.int64)
        ent_buf = np.empty(cap, dtype=np.float64)
        sl_buf_arr = np.empty(cap, dtype=np.float64)
        tp_buf = np.empty(cap, dtype=np.float64)

        cnt = _nb_find_choch_one_side(
            o, h, l, c, atr,
            wing, eqh_tol, 3, close_tol, min_leg, expiry,
            sl_buf, weak_lookback_bars, rr, False,
            occ_buf, ent_buf, sl_buf_arr, tp_buf, 0,
        )
        cnt = _nb_find_choch_one_side(
            inv_o, inv_h, inv_l, inv_c, atr,
            wing, eqh_tol, 3, close_tol, min_leg, expiry,
            sl_buf, weak_lookback_bars, rr, True,
            occ_buf, ent_buf, sl_buf_arr, tp_buf, cnt,
        )

        if cnt == 0:
            out[idx, 0] = 0.0
            out[idx, 1] = 0.0
            out[idx, 2] = 0.0
            out[idx, 3] = initial_balance
            out[idx, 4] = 0.0
            continue

        order = np.argsort(occ_buf[:cnt])
        occ_s = occ_buf[:cnt][order]
        ent_s = ent_buf[:cnt][order]
        sl_s = sl_buf_arr[:cnt][order]
        tp_s = tp_buf[:cnt][order]

        tr_slice = trend_matrix[tw_row] if has_trend else empty_trend
        w, lo, nei, bal, dd = _nb_simulate_backtest(
            h, l, spread,
            occ_s, ent_s, sl_s, tp_s,
            has_trend, tr_slice,
            has_cons, cons_mask,
            initial_balance, risk_amount, min_stop_dist, 96,
            True, allow_tight_sl,
        )
        out[idx, 0] = float(w)
        out[idx, 1] = float(lo)
        out[idx, 2] = float(nei)
        out[idx, 3] = bal
        out[idx, 4] = dd

    return out


# ---------------------------------------------------------------------------
# Fast Vectorized NumPy Fallbacks (used only when neither Rust DLL nor Numba)
# ---------------------------------------------------------------------------

def _np_simulate_backtest(
    high, low, spread,
    occ_locs, entries, sls, tps,
    initial_balance, risk_amount, min_stop_dist, max_pending_bars,
    structure_trend, consolidation_mask, market_entry, allow_tight_sl,
):
    n_bars = high.shape[0]
    balance = float(initial_balance)
    peak = balance
    max_dd = 0.0
    wins = losses = neither = 0

    for i in range(occ_locs.shape[0]):
        occ = int(occ_locs[i])
        if occ < 0 or occ >= n_bars:
            neither += 1
            continue
        entry = float(entries[i])
        sl = float(sls[i])
        tp = float(tps[i])
        is_buy = sl < entry
        entry_sp = float(spread[occ]) if occ < spread.shape[0] else 0.0
        if market_entry and is_buy and entry_sp > 0.0:
            entry += entry_sp
        sl_dist = (entry - sl) if is_buy else (sl - entry)
        if sl_dist <= 0.0:
            continue
        if (not allow_tight_sl) and sl_dist < min_stop_dist:
            continue
        if (not is_buy) and entry_sp > 0.0 and sl_dist <= entry_sp:
            continue
        if structure_trend is not None:
            bias = int(structure_trend[occ])
            if (is_buy and bias != 1) or ((not is_buy) and bias != -1):
                continue
        if consolidation_mask is not None and consolidation_mask[occ]:
            continue

        if market_entry:
            post_h = high[occ:]
            post_l = low[occ:]
            post_sp = spread[occ:]
            skip_tp0 = False
        else:
            fh = high[occ + 1:]
            fl = low[occ + 1:]
            fsp = spread[occ + 1:]
            if max_pending_bars > 0 and fh.shape[0] > max_pending_bars:
                fh = fh[:max_pending_bars]
                fl = fl[:max_pending_bars]
                fsp = fsp[:max_pending_bars]
            em = ((fl + fsp) <= entry) if is_buy else (fh >= entry)
            if not em.any():
                neither += 1
                continue
            ep0 = int(em.argmax())
            if ep0 > 0:
                inv = bool((fl[:ep0] <= sl).any()) if is_buy else bool(((fh[:ep0] + fsp[:ep0]) >= sl).any())
                if inv:
                    neither += 1
                    continue
            start_b = occ + 1 + ep0
            post_h = high[start_b:]
            post_l = low[start_b:]
            post_sp = spread[start_b:]
            skip_tp0 = True

        if is_buy:
            sl_m = post_l <= sl
            tp_m = post_h >= tp
        else:
            sl_m = (post_h + post_sp) >= sl
            tp_m = (post_l + post_sp) <= tp
        if skip_tp0 and tp_m.shape[0] > 0:
            tp_m = tp_m.copy()
            tp_m[0] = False

        has_sl = bool(sl_m.any())
        has_tp = bool(tp_m.any())
        sl_p = int(sl_m.argmax()) if has_sl else post_h.shape[0]
        tp_p = int(tp_m.argmax()) if has_tp else post_l.shape[0]

        if has_sl and sl_p <= tp_p:
            balance -= risk_amount
            losses += 1
        elif has_tp:
            actual_rr = abs(tp - entry) / max(abs(entry - sl), 1e-12)
            balance += risk_amount * actual_rr
            wins += 1
        else:
            neither += 1

        if balance > peak:
            peak = balance
        dd = peak - balance
        if dd > max_dd:
            max_dd = dd

    return wins, losses, neither, balance, max_dd


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------

def fast_structure_trend(high, low, wing):
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    w = max(1, int(wing))
    if _rust_lib is not None:
        out = np.zeros(h.shape[0], dtype=np.int8)
        _rust_lib.compute_structure_trend(
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h.shape[0], w,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        return out
    if _HAS_NUMBA:
        return _nb_structure_trend(h, l, w)
    import pandas as pd
    from currency.unified_trading import _compute_structure_trend
    return _compute_structure_trend(pd.DataFrame({"High": h, "Low": l}), wing=w)


def fast_consolidation_mask(high, low, close, period, max_chop):
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    p = max(2, int(period))
    mc = float(max_chop)
    if _rust_lib is not None:
        out = np.zeros(h.shape[0], dtype=np.uint8)
        _rust_lib.compute_consolidation_mask(
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h.shape[0], p, mc,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out.astype(bool)
    if _HAS_NUMBA:
        return _nb_consolidation_mask(h, l, c, p, mc).astype(bool)
    import pandas as pd
    from currency.unified_trading import _compute_consolidation_mask
    return _compute_consolidation_mask(pd.DataFrame({"High": h, "Low": l, "Close": c}), period=p, max_chop=mc)


def fast_simulate_backtest(
    high, low, spread,
    occ_locs, entries, sls, tps,
    initial_balance, risk_amount, min_stop_dist, max_pending_bars=96,
    structure_trend=None, consolidation_mask=None,
    market_entry=False, allow_tight_sl=False,
):
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    sp = np.ascontiguousarray(spread, dtype=np.float64)
    occ = np.ascontiguousarray(occ_locs, dtype=np.int64)
    ent = np.ascontiguousarray(entries, dtype=np.float64)
    sl_a = np.ascontiguousarray(sls, dtype=np.float64)
    tp_a = np.ascontiguousarray(tps, dtype=np.float64)

    if _rust_lib is not None:
        tr = np.ascontiguousarray(structure_trend, dtype=np.int8) if structure_trend is not None else None
        cm = np.ascontiguousarray(consolidation_mask, dtype=np.uint8) if consolidation_mask is not None else None
        ow, ol, on = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
        ob, od = ctypes.c_double(0.0), ctypes.c_double(0.0)
        _rust_lib.simulate_backtest(
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h.shape[0],
            occ.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ent.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sl_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            occ.shape[0],
            tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if tr is not None else None,
            cm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if cm is not None else None,
            float(initial_balance), float(risk_amount), float(min_stop_dist),
            int(max_pending_bars or 0),
            1 if market_entry else 0, 1 if allow_tight_sl else 0,
            ctypes.byref(ow), ctypes.byref(ol), ctypes.byref(on),
            ctypes.byref(ob), ctypes.byref(od),
        )
        return int(ow.value), int(ol.value), int(on.value), float(ob.value), float(od.value)

    if _HAS_NUMBA:
        has_trend = structure_trend is not None
        tr = np.ascontiguousarray(structure_trend, dtype=np.int8) if has_trend else np.zeros(1, dtype=np.int8)
        has_cons = consolidation_mask is not None
        cm = np.ascontiguousarray(consolidation_mask, dtype=np.uint8) if has_cons else np.zeros(1, dtype=np.uint8)
        w, lo, nei, bal, dd = _nb_simulate_backtest(
            h, l, sp, occ, ent, sl_a, tp_a,
            has_trend, tr, has_cons, cm,
            float(initial_balance), float(risk_amount), float(min_stop_dist),
            int(max_pending_bars or 0), bool(market_entry), bool(allow_tight_sl),
        )
        return int(w), int(lo), int(nei), float(bal), float(dd)

    return _np_simulate_backtest(
        h, l, sp, occ, ent, sl_a, tp_a,
        float(initial_balance), float(risk_amount), float(min_stop_dist),
        int(max_pending_bars or 0), structure_trend, consolidation_mask,
        bool(market_entry), bool(allow_tight_sl),
    )


def fast_eval_choch_batch(
    open_arr, high_arr, low_arr, close_arr, spread_arr,
    params_mat, rr, initial_balance, risk_amount, min_stop_dist,
    weak_lookback_bars=120, allow_tight_sl=True,
    consolidation_mask=None, trend_cache=None,
):
    """Evaluate a batch of N CHoCH chromosomes in parallel (Rust DLL > Numba LLVM > NumPy)."""
    o = np.ascontiguousarray(open_arr, dtype=np.float64)
    h = np.ascontiguousarray(high_arr, dtype=np.float64)
    l = np.ascontiguousarray(low_arr, dtype=np.float64)
    c = np.ascontiguousarray(close_arr, dtype=np.float64)
    sp = np.ascontiguousarray(spread_arr, dtype=np.float64)
    pm = np.ascontiguousarray(params_mat, dtype=np.float64)
    n_cand = pm.shape[0]

    if _rust_lib is not None:
        cm = np.ascontiguousarray(consolidation_mask, dtype=np.uint8) if consolidation_mask is not None else None
        out = np.zeros((n_cand, 5), dtype=np.float64)
        _rust_lib.eval_choch_batch(
            o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h.shape[0],
            cm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if cm is not None else None,
            pm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_cand,
            float(rr), float(initial_balance), float(risk_amount),
            float(min_stop_dist), int(weak_lookback_bars),
            1 if allow_tight_sl else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    if _HAS_NUMBA:
        has_cons = consolidation_mask is not None
        cm = np.ascontiguousarray(consolidation_mask, dtype=np.uint8) if has_cons else np.zeros(1, dtype=np.uint8)
        unique_wings = sorted({int(round(w)) for w in pm[:, 6] if int(round(w)) > 0})
        if unique_wings:
            keys = np.array(unique_wings, dtype=np.int64)
            tmat = np.empty((len(unique_wings), h.shape[0]), dtype=np.int8)
            for idx, w in enumerate(unique_wings):
                if trend_cache is not None and w in trend_cache:
                    tmat[idx] = trend_cache[w]
                else:
                    arr = _nb_structure_trend(h, l, w)
                    if trend_cache is not None:
                        trend_cache[w] = arr
                    tmat[idx] = arr
        else:
            keys = np.zeros(0, dtype=np.int64)
            tmat = np.zeros((0, h.shape[0]), dtype=np.int8)

        return _nb_eval_choch_batch(
            o, h, l, c, sp, has_cons, cm,
            pm, keys, tmat,
            float(rr), float(initial_balance), float(risk_amount),
            float(min_stop_dist), int(weak_lookback_bars), bool(allow_tight_sl),
        )

    # Vectorized NumPy fallback
    import pandas as pd
    from currency.modules.choch_pullback_retest import find_signals as _choch_find
    df = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c})
    out = np.zeros((n_cand, 5), dtype=np.float64)
    for i in range(n_cand):
        trades = _choch_find(
            df,
            wing=max(1, int(round(pm[i, 0]))),
            eqh_tol_atr=max(0.05, float(pm[i, 1])),
            close_tol_frac=float(np.clip(pm[i, 2], 0.01, 0.95)),
            min_leg_atr=max(0.0, float(pm[i, 3])),
            expiry_bars=max(2, int(round(pm[i, 4]))),
            sl_buffer_atr=max(0.0, float(pm[i, 5])),
            sl_anchor="prev",
            weak_lookback_bars=int(weak_lookback_bars),
        )
        if not len(trades):
            out[i] = [0.0, 0.0, 0.0, float(initial_balance), 0.0]
            continue
        ent = trades["Entry"].to_numpy(dtype=float)
        sl_a = trades["Stop_Loss"].to_numpy(dtype=float)
        if rr > 0:
            risk = np.abs(ent - sl_a)
            is_buy = trades["Direction"].str.upper().to_numpy() == "BUY"
            tp_a = np.where(is_buy, ent + risk * rr, ent - risk * rr)
        else:
            tp_a = trades["Take_Profit"].to_numpy(dtype=float)
        occ = trades["EntryPos"].to_numpy(dtype=np.int64)
        tw = int(round(pm[i, 6]))
        tr = None
        if tw > 0:
            if trend_cache is not None and tw in trend_cache:
                tr = trend_cache[tw]
            else:
                tr = fast_structure_trend(h, l, tw)
                if trend_cache is not None:
                    trend_cache[tw] = tr
        w, lo, nei, bal, dd = _np_simulate_backtest(
            h, l, sp, occ, ent, sl_a, tp_a,
            float(initial_balance), float(risk_amount), float(min_stop_dist), 96,
            tr, consolidation_mask, True, bool(allow_tight_sl),
        )
        out[i] = [float(w), float(lo), float(nei), float(bal), float(dd)]
    return out
