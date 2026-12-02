"""Hourly-bar oil strategies (timestamps in America/New_York).

Futures session: 18:00 -> 17:00 ET. EIA weekly inventory report: Wed 10:30 ET
(inside the 10:00 bar). NYMEX settlement: 14:30 ET (inside the 14:00 bar).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import Costs, Trade, atr, ema, nights_between


def _close_trade(trades, costs, t0, t1, d, px_in, px_out, risk, reason, pt, pp):
    cost = costs.spread + costs.swap_per_night * nights_between(t0, t1)
    trades.append(Trade(t0, t1, d, px_in, px_out, risk, cost, reason, pt, pp))


def _manage(df, j0, d, entry, stop, target, j_last, costs, reason, trades, t0=None,
            check_entry_bar=True):
    """Walk bars j0..j_last with a fixed stop/target; worst case on ambiguity.
    Returns index of the bar where the trade ended."""
    O, H, L, C, idx = df.Open.values, df.High.values, df.Low.values, df.Close.values, df.index
    s = costs.slip_stop
    risk = abs(entry - stop)
    t0 = idx[j0] if t0 is None else t0
    pt, pp = [], []
    for j in range(j0, j_last + 1):
        first = (j == j0)
        if first and not check_entry_bar:
            pass
        else:
            hit_stop = (L[j] <= stop) if d == 1 else (H[j] >= stop)
            hit_tgt = target is not None and ((H[j] >= target) if d == 1 else (L[j] <= target))
            if hit_stop:  # stop wins any tie
                px = (min(O[j], stop) - s) if d == 1 else (max(O[j], stop) + s)
                if first:
                    px = stop - s if d == 1 else stop + s
                _close_trade(trades, costs, t0, idx[j], d, entry, px, risk, reason, pt, pp)
                return j
            if hit_tgt and not first:
                px = max(O[j], target) if d == 1 else min(O[j], target)
                _close_trade(trades, costs, t0, idx[j], d, entry, px, risk, reason, pt, pp)
                return j
        pt.append(idx[j]); pp.append(C[j])
    _close_trade(trades, costs, t0, idx[j_last], d, entry, C[j_last], risk, reason, pt[:-1], pp[:-1])
    return j_last


def pullback_ema(df, tp_R=2.0, swing=10, costs=Costs(), max_bars=48, body=0.5):
    """The rule set I suggested earlier in chat, tested honestly on H1:
    trend = EMA50 vs EMA200; setup = bar dips to EMA50 and closes back beyond it
    with a strong body; entry next open; stop beyond the 10-bar swing; target tp_R."""
    e50, e200 = ema(df.Close, 50).values, ema(df.Close, 200).values
    a = atr(df, 24).values
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    lo_sw = df.Low.rolling(swing).min().values
    hi_sw = df.High.rolling(swing).max().values
    n = len(df)
    trades = []
    i = 200
    while i < n - 2:
        rng_ = H[i] - L[i]
        strong_up = C[i] > O[i] and rng_ > 0 and (C[i] - O[i]) >= body * rng_
        strong_dn = C[i] < O[i] and rng_ > 0 and (O[i] - C[i]) >= body * rng_
        d = 0
        if e50[i] > e200[i] and L[i] <= e50[i] < C[i] and strong_up:
            d, stop = 1, lo_sw[i] - 0.02
        elif e50[i] < e200[i] and H[i] >= e50[i] > C[i] and strong_dn:
            d, stop = -1, hi_sw[i] + 0.02
        if d:
            entry = O[i + 1]
            risk = (entry - stop) * d
            if 0.2 * a[i] <= risk <= 4 * a[i]:
                tgt = entry + d * tp_R * risk
                j = _manage(df, i + 1, d, entry, stop, tgt, min(n - 1, i + max_bars),
                            costs, f"PULLBACK tp{tp_R}", trades)
                i = j + 1
                continue
        i += 1
    return trades


def _days(df):
    return df.groupby(df.index.normalize(), sort=True)


def orb(df, start_hour=9, exit_hour=14, stop_mode="opposite", costs=Costs(), weekdays=None,
        tp_R=None, name="ORB"):
    """Opening-range breakout: range = the start_hour bar; stop orders above/below
    from the next bar until exit_hour; flat at the close of the exit_hour bar."""
    trades = []
    pos = {ts: k for k, ts in enumerate(df.index)}
    O, H, L = df.Open.values, df.High.values, df.Low.values
    s = costs.slip_stop
    for day, g in _days(df):
        if weekdays is not None and day.weekday() not in weekdays:
            continue
        hrs = g.index.hour
        r = g[hrs == start_hour]
        win = g[(hrs > start_hour) & (hrs <= exit_hour)]
        if len(r) != 1 or len(win) < 2 or win.index.hour[-1] != exit_hour:
            continue
        up, dn = r.High.iloc[0], r.Low.iloc[0]
        mid = (up + dn) / 2
        if up - dn <= 0.05:
            continue
        j_last = pos[win.index[-1]]
        for ts in win.index:
            j = pos[ts]
            hu, hd = H[j] >= up, L[j] <= dn
            if hu and hd:       # whipsaw inside one hour: assume the loss
                entry = max(O[j], up) + s
                stop = dn if stop_mode == "opposite" else mid
                risk = entry - stop
                _close_trade(trades, costs, ts, ts, 1, entry, stop - s, risk, name, [], [])
                break
            if hu or hd:
                d = 1 if hu else -1
                entry = (max(O[j], up) + s) if d == 1 else (min(O[j], dn) - s)
                stop = (dn if d == 1 else up) if stop_mode == "opposite" else mid
                if (entry - stop) * d <= 0:
                    break
                tgt = entry + d * tp_R * (entry - stop) * d if tp_R else None
                _manage(df, j, d, entry, stop, tgt, j_last, costs, name, trades)
                break
    return trades


def eia_wednesday(df, mode="momentum", hold_to=13, costs=Costs(), min_move_atr=0.0):
    """Wednesdays: the 10:00 ET bar contains the 10:30 EIA release.
    Enter at the 11:00 open in (or against) the direction of that bar,
    stop beyond that bar's extreme, exit at the close of the hold_to bar."""
    trades = []
    pos = {ts: k for k, ts in enumerate(df.index)}
    a = atr(df, 24)
    for day, g in _days(df):
        if day.weekday() != 2:
            continue
        hrs = g.index.hour
        b10, b11 = g[hrs == 10], g[hrs == 11]
        last = g[hrs == hold_to]
        if len(b10) != 1 or len(b11) != 1 or len(last) != 1:
            continue
        move = b10.Close.iloc[0] - b10.Open.iloc[0]
        if abs(move) < min_move_atr * a.loc[b10.index[0]]:
            continue
        d = int(np.sign(move)) * (1 if mode == "momentum" else -1)
        if d == 0:
            continue
        entry = b11.Open.iloc[0]
        stop = b10.Low.iloc[0] - 0.02 if d == 1 else b10.High.iloc[0] + 0.02
        if (entry - stop) * d <= 0.05:
            continue
        _manage(df, pos[b11.index[0]], d, entry, stop, None, pos[last.index[0]], costs,
                f"EIA_{mode}", trades)
    return trades


def donchian_h(df, N=48, M=24, k=3.0, costs=Costs()):
    """Intraday-speed turtle breakout on H1 bars."""
    hiN = df.High.rolling(N).max().shift(1).values
    loN = df.Low.rolling(N).min().shift(1).values
    hiM = df.High.rolling(M).max().shift(1).values
    loM = df.Low.rolling(M).min().shift(1).values
    a = atr(df, 24).shift(1).values
    O, H, L, C, idx = df.Open.values, df.High.values, df.Low.values, df.Close.values, df.index
    s = costs.slip_stop
    trades, p = [], None
    for i in range(len(df)):
        if not (np.isfinite(hiN[i]) and np.isfinite(a[i])):
            continue
        if p is not None:
            if p["d"] == 1:
                stop = max(p["stop0"], loM[i])
                if L[i] <= stop:
                    _close_trade(trades, costs, p["t"], idx[i], 1, p["px"], min(O[i], stop) - s,
                                 p["risk"], "DONH", p["pt"], p["pp"]); p = None; continue
            else:
                stop = min(p["stop0"], hiM[i])
                if H[i] >= stop:
                    _close_trade(trades, costs, p["t"], idx[i], -1, p["px"], max(O[i], stop) + s,
                                 p["risk"], "DONH", p["pt"], p["pp"]); p = None; continue
            p["pt"].append(idx[i]); p["pp"].append(C[i]); continue
        hu, hd = H[i] >= hiN[i], L[i] <= loN[i]
        if hu and hd:
            continue
        if hu or hd:
            d = 1 if hu else -1
            px = (max(O[i], hiN[i]) + s) if d == 1 else (min(O[i], loN[i]) - s)
            stop0 = px - d * k * a[i]
            if (d == 1 and L[i] <= stop0) or (d == -1 and H[i] >= stop0):
                _close_trade(trades, costs, idx[i], idx[i], d, px, stop0 - d * s, k * a[i], "DONH", [], [])
                continue
            p = dict(t=idx[i], d=d, px=px, stop0=stop0, risk=k * a[i], pt=[idx[i]], pp=[C[i]])
    return trades


def hour_of_day_table(df, cut):
    """Average close-to-close move per ET hour, split before/after `cut`."""
    r = df.Close.diff()
    gap = df.index.to_series().diff() > pd.Timedelta(hours=1)
    r[gap.values] = np.nan               # skip session breaks / weekends
    h = pd.DataFrame({"r": r, "hour": df.index.hour, "late": df.index >= cut})
    t = h.groupby(["hour", "late"]).r.agg(["mean", "std", "count"]).unstack("late")
    t.columns = [f"{a}_{'OOS' if b else 'IS'}" for a, b in t.columns]
    t["t_IS"] = t["mean_IS"] / (t["std_IS"] / np.sqrt(t["count_IS"]))
    t["t_OOS"] = t["mean_OOS"] / (t["std_OOS"] / np.sqrt(t["count_OOS"]))
    return t
