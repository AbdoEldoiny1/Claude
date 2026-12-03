"""Exness XAUUSDc prices at fixed New York clock times, one row per session (shared by the intraday scripts).

A session runs 18:00 -> 16:59 New York (gold's daily break is 17:00-18:00) and is named by the day it ends, so the
hours 18:00-23:59 belong to the evening before. A price at a clock time is the first minute bar starting at or after
it, within 5 minutes (else missing): its open bid and ask. "17" is the session's close: the last minute bar before
17:00 (within 10 minutes), its closing bid and ask.
    MID, BID, ASK = matrices(step_minutes=60)     # columns: "18:00", "19:00", ..., "16:00", "17" (the close)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import exness_minutes  # noqa: E402

_cache = {}


def minutes():
    if "m" not in _cache:
        m = exness_minutes()
        _cache["m"] = m
        _cache["T"] = pd.DatetimeIndex(m.ny).values
    return _cache["m"], _cache["T"]


def at(t, stale=5):
    m, T = minutes()
    j = int(np.searchsorted(T, np.datetime64(t)))
    return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else -1


def last_before(t, stale=10):
    m, T = minutes()
    j = int(np.searchsorted(T, np.datetime64(t))) - 1
    return j if j >= 0 and T[j] >= np.datetime64(t - pd.Timedelta(minutes=stale)) else -1


def session_days():
    m, T = minutes()
    d = pd.DatetimeIndex(sorted(set((pd.DatetimeIndex(T) + pd.Timedelta(hours=6)).normalize())))
    return d[d.dayofweek < 5]


def labels(step_minutes=60):
    out = []
    for k in range(0, 23 * 60, step_minutes):                 # 18:00 .. 16:xx
        h, mm = divmod(18 * 60 + k, 60)
        out.append(f"{h % 24:02d}:{mm:02d}")
    return out + ["17"]


def offset(label):
    """Time of a label relative to the session's day (midnight): 18:00 -> -6h, 03:00 -> +3h, "17" -> +17h."""
    if label == "17":
        return pd.Timedelta(hours=17)
    h, mm = map(int, label.split(":"))
    return pd.Timedelta(hours=h - 24 if h >= 18 else h, minutes=mm)


def matrices(step_minutes=60):
    key = ("mat", step_minutes)
    if key in _cache:
        return _cache[key]
    m, T = minutes()
    BO, AO, BC, AC = m.bo.values, m.ao.values, m.bc.values, m.ac.values
    days = session_days()
    labs = labels(step_minutes)
    b = np.full((len(days), len(labs)), np.nan)
    a = np.full((len(days), len(labs)), np.nan)
    for i, d in enumerate(days):
        for k, lab in enumerate(labs):
            if lab == "17":
                j = last_before(d + pd.Timedelta(hours=17))
                if j >= 0:
                    b[i, k], a[i, k] = BC[j], AC[j]
            else:
                j = at(d + offset(lab))
                if j >= 0:
                    b[i, k], a[i, k] = BO[j], AO[j]
    BID = pd.DataFrame(b, index=days, columns=labs)
    ASK = pd.DataFrame(a, index=days, columns=labs)
    MID = (BID + ASK) / 2
    _cache[key] = (MID, BID, ASK)
    return MID, BID, ASK
