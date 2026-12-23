use std::slice;
use std::thread;

#[derive(Clone, Copy)]
struct Swing {
    confirm_pos: usize,
    price: f64,
    is_high: bool,
}

#[derive(Clone, Copy)]
struct TradeSig {
    occ_loc: usize,
    entry: f64,
    sl: f64,
    tp: f64,
}

#[inline]
fn compute_swings(high: &[f64], low: &[f64], wing: usize) -> Vec<Swing> {
    let n = high.len();
    if wing == 0 || n < 2 * wing + 1 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n / (wing + 1));
    for i in wing..(n - wing) {
        let ch = high[i];
        let mut is_h = true;
        for j in (i - wing)..i {
            if !(ch > high[j]) {
                is_h = false;
                break;
            }
        }
        if is_h {
            for j in (i + 1)..=(i + wing) {
                if !(ch >= high[j]) {
                    is_h = false;
                    break;
                }
            }
        }
        if is_h {
            out.push(Swing {
                confirm_pos: i + wing,
                price: ch,
                is_high: true,
            });
        }

        let cl = low[i];
        let mut is_l = true;
        for j in (i - wing)..i {
            if !(cl < low[j]) {
                is_l = false;
                break;
            }
        }
        if is_l {
            for j in (i + 1)..=(i + wing) {
                if !(cl <= low[j]) {
                    is_l = false;
                    break;
                }
            }
        }
        if is_l {
            out.push(Swing {
                confirm_pos: i + wing,
                price: cl,
                is_high: false,
            });
        }
    }
    out
}

fn compute_structure_trend_vec(high: &[f64], low: &[f64], wing: usize) -> Vec<i8> {
    let n = high.len();
    let mut trend = vec![0i8; n];
    if wing == 0 || n < 2 * wing + 1 {
        return trend;
    }
    let swings = compute_swings(high, low, wing);
    let mut h1: Option<f64> = None;
    let mut h2: Option<f64> = None;
    let mut l1: Option<f64> = None;
    let mut l2: Option<f64> = None;
    let mut sw_i = 0usize;
    let mut cur: i8 = 0;

    for bar in 0..n {
        let mut updated = false;
        while sw_i < swings.len() && swings[sw_i].confirm_pos <= bar {
            let sw = swings[sw_i];
            if sw.is_high {
                h2 = h1;
                h1 = Some(sw.price);
            } else {
                l2 = l1;
                l1 = Some(sw.price);
            }
            sw_i += 1;
            updated = true;
        }
        if updated {
            if let (Some(a1), Some(a2), Some(b1), Some(b2)) = (h1, h2, l1, l2) {
                if a1 > a2 && b1 > b2 {
                    cur = 1;
                } else if a1 < a2 && b1 < b2 {
                    cur = -1;
                } else {
                    cur = 0;
                }
            }
        }
        trend[bar] = cur;
    }
    trend
}

fn compute_atr_vec(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let n = high.len();
    let mut atr = vec![f64::NAN; n];
    if n == 0 || period == 0 {
        return atr;
    }
    let mut tr = vec![0.0f64; n];
    tr[0] = high[0] - low[0];
    for i in 1..n {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += tr[i];
        if i >= period {
            sum -= tr[i - period];
        }
        if i + 1 >= period {
            atr[i] = sum / (period as f64);
        }
    }
    atr
}

fn compute_consolidation_vec(high: &[f64], low: &[f64], close: &[f64], period: usize, max_chop: f64) -> Vec<u8> {
    let n = high.len();
    let mut mask = vec![0u8; n];
    let p = period.max(2);
    if n < p + 1 {
        return mask;
    }
    let mut tr = vec![0.0f64; n];
    tr[0] = high[0] - low[0];
    for i in 1..n {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }
    let denom = (p as f64).log10();
    let mut tr_sum = 0.0f64;
    for i in 0..n {
        tr_sum += tr[i];
        if i >= p {
            tr_sum -= tr[i - p];
        }
        if i + 1 >= p {
            let start = i + 1 - p;
            let mut hi = f64::NEG_INFINITY;
            let mut lo = f64::INFINITY;
            for j in start..=i {
                if high[j] > hi { hi = high[j]; }
                if low[j] < lo { lo = low[j]; }
            }
            let span = hi - lo;
            if span <= 1e-12 {
                mask[i] = 1;
            } else if tr_sum > 0.0 {
                let ratio = (tr_sum / span).max(1.0);
                let chop = 100.0 * ratio.log10() / denom;
                if chop >= max_chop {
                    mask[i] = 1;
                }
            }
        }
    }
    mask
}

#[inline]
fn simulate_core(
    high: &[f64],
    low: &[f64],
    spread: &[f64],
    trades: &[TradeSig],
    trend_opt: Option<&[i8]>,
    cons_opt: Option<&[u8]>,
    initial_balance: f64,
    risk_amount: f64,
    min_stop_dist: f64,
    max_pending_bars: i64,
    market_entry: bool,
    allow_tight_sl: bool,
) -> (i64, i64, i64, f64, f64) {
    let n_bars = high.len();
    let mut balance = initial_balance;
    let mut peak = initial_balance;
    let mut max_dd = 0.0f64;
    let mut wins: i64 = 0;
    let mut losses: i64 = 0;
    let mut neither: i64 = 0;

    for t in trades {
        let occ = t.occ_loc;
        if occ >= n_bars {
            neither += 1;
            continue;
        }
        let mut entry = t.entry;
        let sl = t.sl;
        let tp = t.tp;
        let is_buy = sl < entry;
        let entry_sp = if occ < spread.len() { spread[occ] } else { 0.0 };

        if market_entry && is_buy && entry_sp > 0.0 {
            entry += entry_sp;
        }

        let sl_dist = if is_buy { entry - sl } else { sl - entry };
        if sl_dist <= 0.0 {
            continue;
        }
        if !allow_tight_sl && sl_dist < min_stop_dist {
            continue;
        }
        if !is_buy && entry_sp > 0.0 && sl_dist <= entry_sp {
            continue;
        }

        if let Some(tr) = trend_opt {
            let bias = tr[occ];
            if (is_buy && bias != 1) || (!is_buy && bias != -1) {
                continue;
            }
        }
        if let Some(cm) = cons_opt {
            if cm[occ] != 0 {
                continue;
            }
        }

        let start_bar: usize;
        let skip_same_bar_tp: bool;

        if market_entry {
            start_bar = occ;
            skip_same_bar_tp = false;
        } else {
            let mut fill_bar: Option<usize> = None;
            let search_start = occ + 1;
            let search_end = if max_pending_bars > 0 {
                n_bars.min(search_start.saturating_add(max_pending_bars as usize))
            } else {
                n_bars
            };
            let mut invalidated = false;
            for k in search_start..search_end {
                let sp = spread[k];
                let filled = if is_buy {
                    (low[k] + sp) <= entry
                } else {
                    high[k] >= entry
                };
                if filled {
                    fill_bar = Some(k);
                    break;
                }
                let hit_sl_pre = if is_buy {
                    low[k] <= sl
                } else {
                    (high[k] + sp) >= sl
                };
                if hit_sl_pre {
                    invalidated = true;
                    break;
                }
            }
            if invalidated || fill_bar.is_none() {
                neither += 1;
                continue;
            }
            start_bar = fill_bar.unwrap();
            skip_same_bar_tp = true;
        }

        let mut outcome: i8 = 0; // 0=neither, 1=win, -1=loss
        for k in start_bar..n_bars {
            let sp = spread[k];
            let hit_sl = if is_buy {
                low[k] <= sl
            } else {
                (high[k] + sp) >= sl
            };
            let hit_tp = if skip_same_bar_tp && k == start_bar {
                false
            } else if is_buy {
                high[k] >= tp
            } else {
                (low[k] + sp) <= tp
            };
            if hit_sl {
                outcome = -1;
                break;
            }
            if hit_tp {
                outcome = 1;
                break;
            }
        }

        if outcome == -1 {
            balance -= risk_amount;
            losses += 1;
        } else if outcome == 1 {
            let actual_rr = (tp - entry).abs() / (entry - sl).abs().max(1e-12);
            balance += risk_amount * actual_rr;
            wins += 1;
        } else {
            neither += 1;
        }

        if balance > peak {
            peak = balance;
        }
        let dd = peak - balance;
        if dd > max_dd {
            max_dd = dd;
        }
    }

    (wins, losses, neither, balance, max_dd)
}

#[derive(Clone, Copy)]
struct ChochParams {
    wing: usize,
    eqh_tol_atr: f64,
    eqh_lookback_swings: usize,
    close_tol_frac: f64,
    min_leg_atr: f64,
    expiry_bars: usize,
    sl_buffer_atr: f64,
    weak_lookback_bars: usize,
    sl_anchor_prev: bool,
    rr: f64,
}

fn find_choch_one_side(
    o: &[f64],
    h: &[f64],
    l: &[f64],
    c: &[f64],
    atr: &[f64],
    p: &ChochParams,
    is_buy_side: bool,
    out: &mut Vec<TradeSig>,
) {
    let n = o.len();
    if n < 25 || n < 2 * p.wing + 5 {
        return;
    }
    let swings = compute_swings(h, l, p.wing);
    let mut sh: Vec<(usize, f64)> = Vec::new();
    let mut sl_vec: Vec<(usize, f64)> = Vec::new();
    for sw in &swings {
        if sw.is_high {
            sh.push((sw.confirm_pos, sw.price));
        } else {
            sl_vec.push((sw.confirm_pos, sw.price));
        }
    }
    if sh.len() < 2 || sl_vec.len() < 2 {
        return;
    }

    let mut used_strong: Vec<usize> = Vec::new();
    let mut kh_ptr: usize = 0;
    let mut kl_ptr: usize = 0;

    let mut has_setup = false;
    let mut s_strong = 0.0f64;
    let mut s_prev_high = 0.0f64;
    let mut s_crossed = 0.0f64;
    let mut s_choch_pos = 0usize;
    let mut s_weak = 0.0f64;
    let mut s_tol = 0.0f64;
    let mut s_post_low = 0.0f64;
    let mut s_leg_done = false;
    let mut s_pull_high = f64::NEG_INFINITY;
    let mut s_pull_pos = 0usize;
    let mut s_close_enough = false;

    for i in 20..(n - 1) {
        let cur_atr = atr[i];
        if !cur_atr.is_finite() || cur_atr <= 0.0 {
            continue;
        }
        if has_setup {
            if i - s_choch_pos > p.expiry_bars {
                has_setup = false;
            } else if c[i] > s_crossed + s_tol {
                has_setup = false;
            } else {
                if l[i] < s_post_low {
                    s_post_low = l[i];
                }
                if s_post_low <= s_crossed - p.min_leg_atr * cur_atr {
                    s_leg_done = true;
                }
                if s_leg_done {
                    if h[i] > s_pull_high {
                        s_pull_high = h[i];
                        s_pull_pos = i;
                    }
                    if s_pull_high >= s_crossed - s_tol {
                        s_close_enough = true;
                    }
                    if s_close_enough && i > s_pull_pos && c[i] < o[i] && c[i] < l[i - 1] {
                        let entry = o[i + 1];
                        let sl_ref = if p.sl_anchor_prev { s_prev_high } else { s_strong };
                        let stop = sl_ref + p.sl_buffer_atr * cur_atr;
                        let risk = stop - entry;
                        if risk > 0.0 && s_weak < entry {
                            let tp = if p.rr > 0.0 {
                                entry - risk * p.rr
                            } else {
                                s_weak
                            };
                            if is_buy_side {
                                out.push(TradeSig {
                                    occ_loc: i + 1,
                                    entry: -entry,
                                    sl: -stop,
                                    tp: -tp,
                                });
                            } else {
                                out.push(TradeSig {
                                    occ_loc: i + 1,
                                    entry,
                                    sl: stop,
                                    tp,
                                });
                            }
                        }
                        has_setup = false;
                        continue;
                    }
                }
            }
            if has_setup {
                continue;
            }
        }

        while kh_ptr < sh.len() && sh[kh_ptr].0 <= i {
            kh_ptr += 1;
        }
        while kl_ptr < sl_vec.len() && sl_vec[kl_ptr].0 <= i {
            kl_ptr += 1;
        }
        if kh_ptr < 2 || kl_ptr < 2 {
            continue;
        }
        let kh = kh_ptr - 1;
        let kl = kl_ptr - 1;
        let (strong_pos, strong) = sh[kh];
        let prev_high = sh[kh - 1].1;
        let (crossed_pos, crossed) = sl_vec[kl];
        let prev_low = sl_vec[kl - 1].1;

        if used_strong.binary_search(&strong_pos).is_ok() {
            continue;
        }
        if !(strong > prev_high && crossed > prev_low) {
            continue;
        }
        if crossed_pos > strong_pos {
            continue;
        }
        if !(c[i - 1] >= crossed && crossed > c[i]) {
            continue;
        }
        let eqh_start = kh.saturating_sub(p.eqh_lookback_swings);
        let mut has_eqh = false;
        let eqh_floor = strong - p.eqh_tol_atr * cur_atr;
        for &(_, v) in &sh[eqh_start..kh] {
            if v >= eqh_floor && v < strong {
                has_eqh = true;
                break;
            }
        }
        if !has_eqh {
            continue;
        }
        let strong_bar = strong_pos - p.wing;
        let mut max_c = f64::NEG_INFINITY;
        for &cv in &c[strong_bar..=i] {
            if cv > max_c { max_c = cv; }
        }
        if max_c > strong {
            continue;
        }
        let lo_start = i.saturating_sub(p.weak_lookback_bars);
        let mut weak = f64::INFINITY;
        for &lv in &l[lo_start..=strong_bar] {
            if lv < weak { weak = lv; }
        }
        if !(weak < crossed) {
            continue;
        }
        if let Err(pos) = used_strong.binary_search(&strong_pos) {
            used_strong.insert(pos, strong_pos);
        }
        has_setup = true;
        s_strong = strong;
        s_prev_high = prev_high;
        s_crossed = crossed;
        s_choch_pos = i;
        s_weak = weak;
        s_tol = p.close_tol_frac * (strong - crossed);
        s_post_low = l[i];
        s_leg_done = false;
        s_pull_high = f64::NEG_INFINITY;
        s_pull_pos = i;
        s_close_enough = false;
    }
}

#[no_mangle]
pub unsafe extern "C" fn simulate_backtest(
    high_ptr: *const f64,
    low_ptr: *const f64,
    spread_ptr: *const f64,
    n_bars: usize,
    occ_ptr: *const i64,
    entry_ptr: *const f64,
    sl_ptr: *const f64,
    tp_ptr: *const f64,
    n_trades: usize,
    trend_ptr: *const i8,
    cons_ptr: *const u8,
    initial_balance: f64,
    risk_amount: f64,
    min_stop_dist: f64,
    max_pending_bars: i64,
    market_entry: u8,
    allow_tight_sl: u8,
    out_wins: *mut i64,
    out_losses: *mut i64,
    out_neither: *mut i64,
    out_final_balance: *mut f64,
    out_max_dd: *mut f64,
) {
    if n_bars == 0 || n_trades == 0 {
        *out_wins = 0;
        *out_losses = 0;
        *out_neither = 0;
        *out_final_balance = initial_balance;
        *out_max_dd = 0.0;
        return;
    }
    let high = slice::from_raw_parts(high_ptr, n_bars);
    let low = slice::from_raw_parts(low_ptr, n_bars);
    let spread = slice::from_raw_parts(spread_ptr, n_bars);
    let occs = slice::from_raw_parts(occ_ptr, n_trades);
    let entries = slice::from_raw_parts(entry_ptr, n_trades);
    let sls = slice::from_raw_parts(sl_ptr, n_trades);
    let tps = slice::from_raw_parts(tp_ptr, n_trades);
    let trend_opt = if trend_ptr.is_null() { None } else { Some(slice::from_raw_parts(trend_ptr, n_bars)) };
    let cons_opt = if cons_ptr.is_null() { None } else { Some(slice::from_raw_parts(cons_ptr, n_bars)) };

    let mut trades = Vec::with_capacity(n_trades);
    for i in 0..n_trades {
        if occs[i] >= 0 {
            trades.push(TradeSig {
                occ_loc: occs[i] as usize,
                entry: entries[i],
                sl: sls[i],
                tp: tps[i],
            });
        }
    }

    let (w, l, nei, bal, dd) = simulate_core(
        high, low, spread, &trades, trend_opt, cons_opt,
        initial_balance, risk_amount, min_stop_dist, max_pending_bars,
        market_entry != 0, allow_tight_sl != 0,
    );
    *out_wins = w;
    *out_losses = l;
    *out_neither = nei;
    *out_final_balance = bal;
    *out_max_dd = dd;
}

#[no_mangle]
pub unsafe extern "C" fn compute_structure_trend(
    high_ptr: *const f64,
    low_ptr: *const f64,
    n_bars: usize,
    wing: usize,
    out_trend: *mut i8,
) {
    if n_bars == 0 || high_ptr.is_null() || low_ptr.is_null() || out_trend.is_null() {
        return;
    }
    let high = slice::from_raw_parts(high_ptr, n_bars);
    let low = slice::from_raw_parts(low_ptr, n_bars);
    let vec = compute_structure_trend_vec(high, low, wing.max(1));
    let out = slice::from_raw_parts_mut(out_trend, n_bars);
    out.copy_from_slice(&vec);
}

#[no_mangle]
pub unsafe extern "C" fn compute_consolidation_mask(
    high_ptr: *const f64,
    low_ptr: *const f64,
    close_ptr: *const f64,
    n_bars: usize,
    period: usize,
    max_chop: f64,
    out_mask: *mut u8,
) {
    if n_bars == 0 || high_ptr.is_null() || low_ptr.is_null() || close_ptr.is_null() || out_mask.is_null() {
        return;
    }
    let high = slice::from_raw_parts(high_ptr, n_bars);
    let low = slice::from_raw_parts(low_ptr, n_bars);
    let close = slice::from_raw_parts(close_ptr, n_bars);
    let vec = compute_consolidation_vec(high, low, close, period.max(2), max_chop);
    let out = slice::from_raw_parts_mut(out_mask, n_bars);
    out.copy_from_slice(&vec);
}

/// Parallel batch evaluator for ChochScalper / ChochPullbackRetest chromosomes.
/// Each candidate row in `params_ptr` has 7 f64 values:
///   [wing, eqh_tol_atr, close_tol_frac, min_leg_atr, expiry_bars, sl_buffer_atr, trend_wing]
/// Writes 5 f64 values per candidate into `out_ptr`:
///   [wins, losses, neither, final_balance, max_dd]
#[no_mangle]
pub unsafe extern "C" fn eval_choch_batch(
    open_ptr: *const f64,
    high_ptr: *const f64,
    low_ptr: *const f64,
    close_ptr: *const f64,
    spread_ptr: *const f64,
    n_bars: usize,
    cons_ptr: *const u8,
    params_ptr: *const f64,
    n_candidates: usize,
    rr: f64,
    initial_balance: f64,
    risk_amount: f64,
    min_stop_dist: f64,
    weak_lookback_bars: usize,
    allow_tight_sl: u8,
    out_ptr: *mut f64,
) {
    if n_bars == 0 || n_candidates == 0 {
        return;
    }
    let open = slice::from_raw_parts(open_ptr, n_bars);
    let high = slice::from_raw_parts(high_ptr, n_bars);
    let low = slice::from_raw_parts(low_ptr, n_bars);
    let close = slice::from_raw_parts(close_ptr, n_bars);
    let spread = slice::from_raw_parts(spread_ptr, n_bars);
    let cons_opt = if cons_ptr.is_null() { None } else { Some(slice::from_raw_parts(cons_ptr, n_bars)) };
    let params = slice::from_raw_parts(params_ptr, n_candidates * 7);
    let out = slice::from_raw_parts_mut(out_ptr, n_candidates * 5);

    let atr = compute_atr_vec(high, low, close, 14);
    let inv_o: Vec<f64> = open.iter().map(|&v| -v).collect();
    let inv_h: Vec<f64> = low.iter().map(|&v| -v).collect();
    let inv_l: Vec<f64> = high.iter().map(|&v| -v).collect();
    let inv_c: Vec<f64> = close.iter().map(|&v| -v).collect();

    // Precompute any unique trend wings requested in this batch
    let mut unique_wings: Vec<usize> = Vec::new();
    for i in 0..n_candidates {
        let tw = params[i * 7 + 6].round().max(0.0) as usize;
        if tw > 0 && !unique_wings.contains(&tw) {
            unique_wings.push(tw);
        }
    }
    let trend_arrays: Vec<(usize, Vec<i8>)> = unique_wings
        .into_iter()
        .map(|w| (w, compute_structure_trend_vec(high, low, w)))
        .collect();

    let n_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_candidates);
    let chunk_size = (n_candidates + n_threads - 1) / n_threads;

    thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_size * 5).enumerate() {
            let start_c = chunk_idx * chunk_size;
            let count = out_chunk.len() / 5;
            let trend_ref = &trend_arrays;
            let atr_ref = &atr;
            let inv_o_ref = &inv_o;
            let inv_h_ref = &inv_h;
            let inv_l_ref = &inv_l;
            let inv_c_ref = &inv_c;

            scope.spawn(move || {
                let mut sigs: Vec<TradeSig> = Vec::with_capacity(256);
                for local_i in 0..count {
                    let c_idx = start_c + local_i;
                    let base = c_idx * 7;
                    let cp = ChochParams {
                        wing: (params[base].round() as i64).clamp(1, 20) as usize,
                        eqh_tol_atr: params[base + 1].max(0.05),
                        eqh_lookback_swings: 3,
                        close_tol_frac: params[base + 2].clamp(0.01, 0.95),
                        min_leg_atr: params[base + 3].max(0.0),
                        expiry_bars: (params[base + 4].round() as i64).clamp(2, 200) as usize,
                        sl_buffer_atr: params[base + 5].max(0.0),
                        weak_lookback_bars: weak_lookback_bars.max(20),
                        sl_anchor_prev: true,
                        rr,
                    };
                    let tw = params[base + 6].round().max(0.0) as usize;
                    let trend_opt = if tw > 0 {
                        trend_ref.iter().find(|(w, _)| *w == tw).map(|(_, v)| v.as_slice())
                    } else {
                        None
                    };

                    sigs.clear();
                    find_choch_one_side(open, high, low, close, atr_ref, &cp, false, &mut sigs);
                    find_choch_one_side(inv_o_ref, inv_h_ref, inv_l_ref, inv_c_ref, atr_ref, &cp, true, &mut sigs);
                    sigs.sort_unstable_by_key(|s| s.occ_loc);

                    let (w, l, nei, bal, dd) = simulate_core(
                        high, low, spread, &sigs, trend_opt, cons_opt,
                        initial_balance, risk_amount, min_stop_dist, 96,
                        true, allow_tight_sl != 0,
                    );
                    let ob = local_i * 5;
                    out_chunk[ob] = w as f64;
                    out_chunk[ob + 1] = l as f64;
                    out_chunk[ob + 2] = nei as f64;
                    out_chunk[ob + 3] = bal;
                    out_chunk[ob + 4] = dd;
                }
            });
        }
    });
}
