"""Original strategy ideas designed for crude oil's behaviour, tested with the
same no-look-ahead, worst-case-fill rules as everything else.

A  REGIME SWITCH   : oil alternates between trending (crises) and choppy regimes.
                     Measure it with Kaufman's efficiency ratio; trade breakouts only
                     when trending and fade Bollinger extremes only when choppy.
B  WEEKEND GAP     : geopolitical news lands on weekends; test whether Sunday-open
                     gaps get faded (gap fill) or continue.
C  COIL            : volatility compression (NR7 / inside day / tight 5-day box) tends to
                     resolve with expansion: OCO breakout of the coil.
D  POST-EIA DRIFT  : does a big Wednesday (inventory day) move carry into Thu-Fri?
E  RUBBER BAND     : after an extreme stretch from the 20-day mean AND a reversal
                     candle, fade back to the mean.
F  TREND DIP       : only buy short-term dips (RSI2) inside a fresh 55-day-high trend
                     (and the mirror for shorts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import Costs, Trade, atr, rsi, nights_between
from strategies_daily import _in_blackout


def _finish(trades, costs, t0, t1, d, entry, px, risk, reason, pt, pp):
    cost = costs.spread + costs.swap_per_night * nights_between(t0, t1)
    trades.append(Trade(t0, t1, d, entry, px, risk, cost, reason, list(pt), list(pp)))


def _run(df, i0, d, entry, stop, costs, trades, reason, target=None, max_days=None,
         trail_n=None, exit_cond=None, blackout=None):
    """Manage one daily position from bar i0 (already filled at `entry`).
    Stop has priority over target in the same bar (worst case). exit_cond(j) is
    checked on the close of bar j and executed at the next open.
    Returns the bar index where the trade ended."""
    O, H, L, C, idx = df.Open.values, df.High.values, df.Low.values, df.Close.values, df.index
    s = costs.slip_stop
    risk = abs(entry - stop)
    t0 = idx[i0]
    pt, pp = [], []
    lo_tr = df.Low.rolling(trail_n).min().shift(1).values if trail_n else None
    hi_tr = df.High.rolling(trail_n).max().shift(1).values if trail_n else None
    pending_exit = False
    n = len(df)
    for j in range(i0, n):
        if j > i0 and (pending_exit or _in_blackout(idx[j], blackout)):
            _finish(trades, costs, t0, idx[j], d, entry, O[j], risk, reason, pt, pp)
            return j
        st = stop
        if trail_n and j > i0 and np.isfinite(lo_tr[j]):
            st = max(stop, lo_tr[j]) if d == 1 else min(stop, hi_tr[j])
        hit_stop = (L[j] <= st) if d == 1 else (H[j] >= st)
        if hit_stop:
            if j == i0:
                px = st - s if d == 1 else st + s
            else:
                px = (min(O[j], st) - s) if d == 1 else (max(O[j], st) + s)
            _finish(trades, costs, t0, idx[j], d, entry, px, risk, reason, pt, pp)
            return j
        if target is not None and j > i0:
            if (d == 1 and H[j] >= target) or (d == -1 and L[j] <= target):
                px = max(O[j], target) if d == 1 else min(O[j], target)
                _finish(trades, costs, t0, idx[j], d, entry, px, risk, reason, pt, pp)
                return j
        pt.append(idx[j]); pp.append(C[j])
        days_held = j - i0 + 1
        if max_days is not None and days_held >= max_days:
            _finish(trades, costs, t0, idx[j], d, entry, C[j], risk, reason, pt[:-1], pp[:-1])
            return j
        if exit_cond is not None and exit_cond(j, d):
            pending_exit = True
    _finish(trades, costs, t0, idx[n - 1], d, entry, C[n - 1], risk, reason, pt[:-1], pp[:-1])
    return n - 1


# ---------------------------------------------------------------------------
def regime_switch(df, n=20, hi=0.35, lo=0.20, costs=Costs(), blackout=None):
    C_ = df.Close
    er = ((C_ - C_.shift(n)).abs() / C_.diff().abs().rolling(n).sum()).shift(1).values
    a = atr(df, 20).shift(1).values
    hi20 = df.High.rolling(20).max().shift(1).values
    lo20 = df.Low.rolling(20).min().shift(1).values
    sma = C_.rolling(20).mean()
    sd_ = C_.rolling(20).std()
    bb_lo, bb_hi, sma_v = (sma - 2 * sd_).values, (sma + 2 * sd_).values, sma.values
    O, H, L, C, idx = df.Open.values, df.High.values, df.Low.values, df.Close.values, df.index
    s = costs.slip_stop
    trades = []
    i = 21
    while i < len(df):
        if not (np.isfinite(er[i]) and np.isfinite(a[i])) or _in_blackout(idx[i], blackout):
            i += 1; continue
        if er[i] > hi:                                   # trending: breakout
            hu, hd = H[i] >= hi20[i], L[i] <= lo20[i]
            if hu != hd:
                d = 1 if hu else -1
                px = (max(O[i], hi20[i]) + s) if d == 1 else (min(O[i], lo20[i]) - s)
                j = _run(df, i, d, px, px - d * 2 * a[i], costs, trades, "REGIME_trend",
                         trail_n=10, blackout=blackout)
                i = j + 1; continue
        elif er[i] < lo:                                 # choppy: fade the band
            c1 = C[i - 1]
            d = 1 if c1 < bb_lo[i - 1] else (-1 if c1 > bb_hi[i - 1] else 0)
            if d:
                px = O[i]
                j = _run(df, i, d, px, px - d * 2 * a[i], costs, trades, "REGIME_chop",
                         max_days=10, blackout=blackout,
                         exit_cond=lambda k, dd: (C[k] > sma_v[k]) if dd == 1 else (C[k] < sma_v[k]))
                i = j + 1; continue
        i += 1
    return trades


def weekend_gap(df, x=0.5, mode="fade", hold=1, costs=Costs(), blackout=None):
    a = atr(df, 20).values
    O, C, idx = df.Open.values, df.Close.values, df.index
    trades = []
    i = 21
    while i < len(df):
        weekend = (idx[i] - idx[i - 1]).days >= 2
        if weekend and np.isfinite(a[i - 1]) and not _in_blackout(idx[i], blackout):
            g = (O[i] - C[i - 1]) / a[i - 1]
            if abs(g) >= x:
                d = -int(np.sign(g)) if mode == "fade" else int(np.sign(g))
                px = O[i] + d * 0.03                     # Sunday-open spreads are wide
                tgt = C[i - 1] if mode == "fade" else None
                j = _run(df, i, d, px, px - d * a[i - 1], costs, trades, f"GAP_{mode}",
                         target=tgt, max_days=hold, blackout=blackout)
                i = j + 1; continue
        i += 1
    return trades


def coil(df, variant="nr7_inside", exit_mode="time", hold=5, costs=Costs(), blackout=None):
    H_, L_ = df.High, df.Low
    rng = H_ - L_
    nr7 = rng <= rng.rolling(7).min()
    inside = (H_ < H_.shift()) & (L_ > L_.shift())
    box = H_.rolling(5).max() - L_.rolling(5).min()
    comp = (box / atr(df, 50)).rolling(250).rank(pct=True) < 0.10
    if variant == "nr7":
        setup, up, dn = nr7, H_, L_
    elif variant == "nr7_inside":
        setup, up, dn = nr7 & inside, H_, L_
    else:
        setup, up, dn = comp, H_.rolling(5).max(), L_.rolling(5).min()
    setup, up, dn = setup.shift(1).fillna(False).values, (up.shift(1) + 0.02).values, (dn.shift(1) - 0.02).values
    O, H, L, idx = df.Open.values, df.High.values, df.Low.values, df.index
    s = costs.slip_stop
    trades = []
    i = 260
    while i < len(df):
        if setup[i] and not _in_blackout(idx[i], blackout):
            hu, hd = H[i] >= up[i], L[i] <= dn[i]
            if hu and hd:                               # whipsaw: assume full loss
                px = max(O[i], up[i]) + s
                _finish(trades, costs, idx[i], idx[i], 1, px, dn[i] - s, px - dn[i], f"COIL_{variant}", [], [])
                i += 1; continue
            if hu or hd:
                d = 1 if hu else -1
                px = (max(O[i], up[i]) + s) if d == 1 else (min(O[i], dn[i]) - s)
                stop = dn[i] if d == 1 else up[i]
                kw = dict(max_days=hold) if exit_mode == "time" else dict(trail_n=5, max_days=40)
                j = _run(df, i, d, px, stop, costs, trades, f"COIL_{variant}", blackout=blackout, **kw)
                i = j + 1; continue
        i += 1
    return trades


def post_eia(df, x=0.5, mode="go", hold=2, costs=Costs(), blackout=None):
    a = atr(df, 20).values
    O, C, idx = df.Open.values, df.Close.values, df.index
    trades = []
    i = 21
    while i < len(df) - 1:
        if idx[i].weekday() == 2 and np.isfinite(a[i]) and not _in_blackout(idx[i + 1], blackout):
            m = (C[i] - O[i]) / a[i]
            if abs(m) >= x:
                d = int(np.sign(m)) * (1 if mode == "go" else -1)
                px = O[i + 1]
                j = _run(df, i + 1, d, px, px - d * 1.5 * a[i], costs, trades, f"EIA_{mode}",
                         max_days=hold, blackout=blackout)
                i = j + 1; continue
        i += 1
    return trades


def rubber_band(df, zt=2.5, rev=0.6, max_days=7, costs=Costs(), blackout=None):
    a = atr(df, 20).values
    sma = df.Close.rolling(20).mean().values
    O, H, L, C, idx = df.Open.values, df.High.values, df.Low.values, df.Close.values, df.index
    trades = []
    i = 21
    while i < len(df) - 1:
        if np.isfinite(a[i]) and np.isfinite(sma[i]) and H[i] > L[i] and not _in_blackout(idx[i + 1], blackout):
            z = (C[i] - sma[i]) / a[i]
            pos_in_bar = (C[i] - L[i]) / (H[i] - L[i])
            d = 0
            if z < -zt and pos_in_bar >= rev:
                d, stop = 1, L[i] - 0.5 * a[i]
            elif z > zt and pos_in_bar <= 1 - rev:
                d, stop = -1, H[i] + 0.5 * a[i]
            if d:
                px = O[i + 1]
                tgt = sma[i]
                if (tgt - px) * d > 0 and (px - stop) * d > 0:
                    j = _run(df, i + 1, d, px, stop, costs, trades, "RUBBER", target=tgt,
                             max_days=max_days, blackout=blackout)
                    i = j + 1; continue
        i += 1
    return trades


def trend_dip(df, rsi_th=15, exit_mode="2R", costs=Costs(), blackout=None):
    a = atr(df, 20).values
    r2 = rsi(df.Close, 2).values
    sma100 = df.Close.rolling(100).mean().values
    fresh_hi = (df.High.rolling(10).max() >= df.High.rolling(55).max()).values
    fresh_lo = (df.Low.rolling(10).min() <= df.Low.rolling(55).min()).values
    hi5 = df.High.rolling(5).max().values
    lo5 = df.Low.rolling(5).min().values
    O, C, idx = df.Open.values, df.Close.values, df.index
    trades = []
    i = 100
    while i < len(df) - 1:
        if np.isfinite(a[i]) and np.isfinite(r2[i]) and not _in_blackout(idx[i + 1], blackout):
            d = 0
            if fresh_hi[i] and C[i] > sma100[i] and r2[i] < rsi_th:
                d = 1
            elif fresh_lo[i] and C[i] < sma100[i] and r2[i] > 100 - rsi_th:
                d = -1
            if d:
                px = O[i + 1]
                stop = px - d * 2 * a[i]
                if exit_mode == "2R":
                    j = _run(df, i + 1, d, px, stop, costs, trades, "TRENDDIP_2R",
                             target=px + d * 2 * abs(px - stop) , max_days=15, blackout=blackout)
                else:
                    j = _run(df, i + 1, d, px, stop, costs, trades, "TRENDDIP_mom", max_days=15,
                             blackout=blackout,
                             exit_cond=lambda k, dd: (C[k] >= hi5[k - 1]) if dd == 1 else (C[k] <= lo5[k - 1]))
                i = j + 1; continue
        i += 1
    return trades
