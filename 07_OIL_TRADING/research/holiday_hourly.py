"""Exploratory: hour-by-hour path of WTI around pre-holiday days (Yahoo CL=F hourly, last ~2.4 years only).

Cumulative return from the previous session's 14:00 New York price, sampled at fixed clock hours,
for pre-holiday days vs 300 random normal days. Few events (about 21): a description, not a test.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
h = pd.read_csv(os.path.join(ROOT, "data", "CLF_1h.csv"))
h["ts"] = pd.to_datetime(h.Datetime, utc=True).dt.tz_convert("America/New_York")
c = h.set_index("ts").sort_index().Close
naive = c.index.tz_localize(None)
days = pd.DatetimeIndex(sorted({t.normalize() for t in naive[c.index.hour == 13]}))
pre = pre_holiday_days(days)
GRID = {-10: "15:00 day before", -6: "18:00 day before", -2: "22:00 day before", 2: "02:00", 6: "06:00", 9: "09:00",
        10: "10:00", 11: "11:00", 12: "12:00", 13: "13:00", 14: "14:00", 15: "15:00", 16: "16:00"}


def path(day):
    i = days.get_loc(day)
    prev = days[i - 1]
    start = c[(naive >= prev + pd.Timedelta(hours=13)) & (naive < prev + pd.Timedelta(hours=14))]
    if start.empty:
        return None
    w = c[(naive >= prev + pd.Timedelta(hours=14)) & (naive <= day + pd.Timedelta(hours=16))]
    if (w.pct_change().abs() > 0.04).any():           # contract-roll jump or bad print
        return None
    x = w / start.iloc[0] - 1
    s = pd.Series(x.values, index=[(t - day).total_seconds() / 3600 for t in w.index.tz_localize(None)])
    return {g: (s[s.index <= g].iloc[-1] if (s.index <= g).any() else np.nan) for g in GRID}


rng = np.random.default_rng(0)
others = [d for d in days[1:] if d not in pre.index]
A = pd.DataFrame([p for p in (path(d) for d in pre.index) if p]) * 100
B = pd.DataFrame([p for p in (path(d) for d in rng.choice(others, 300, replace=False)) if p]) * 100
res = dict(period=f"{days[0].date()}..{days[-1].date()}", n_pre=len(A), n_control=len(B), path_pct={})
for g, name in GRID.items():
    a, b = A[g].dropna(), B[g].dropna()
    res["path_pct"][name] = dict(pre_holiday=round(float(a.mean()), 3), t=round(float(a.mean() / a.std() * np.sqrt(len(a))), 2),
                                 normal_days=round(float(b.mean()), 3))
json.dump(res, open(os.path.join(ROOT, "results", "holiday_hourly.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
