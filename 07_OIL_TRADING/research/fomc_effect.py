"""Does oil drift before the Fed's scheduled rate decisions (FOMC), like stocks do?

Stocks rise in the 24 hours before scheduled FOMC announcements (Lucca & Moench 2015), mostly before 2011.
Is there anything like it in oil, and is it still there?
Dates: data/fomc_dates.csv, the last day of every SCHEDULED meeting 1994-2026, from federalreserve.gov
(fomccalendars.htm and fomchistorical1994..2020.htm). Unscheduled meetings, conference calls and notation votes are
left out. The statement comes out at 14:00-14:15 New York, just before the 14:30 oil settlement, so the FOMC-day
return (settle to settle) is almost all "before the decision".
Windows (close to close): day before, FOMC day, day after.
Placebo: random days from the SAME weekday and year (most FOMC days are Wednesdays, the EIA inventory day),
20,000 draws. IS 1994-2010 (the period Lucca & Moench studied), OOS 2011-2026.
Same six oil series and costs as holiday_effect.py, plus the S&P 500 to check the date list.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
src = os.path.join(HERE, "holiday_effect.py")
ns = {"__file__": src}
exec(compile(open(src, encoding="utf-8").read().split("ser, uso, raw, carry = load()")[0], src, "exec"), ns)
describe, DATA, OUT, HOL, SKIP = ns["describe"], ns["DATA"], ns["OUT"], ns["HOL"], ns["SKIP"]
rng = np.random.default_rng(31)

F = pd.DatetimeIndex(pd.read_csv(os.path.join(DATA, "fomc_dates.csv"), parse_dates=["announcement_day"]).announcement_day)
ser, uso, raw, carry = ns["load"]()
spx = pd.read_csv(os.path.join(DATA, "SPX_1d.csv"), index_col=0, parse_dates=True).Close.pct_change()
spx = spx[(spx.index < SKIP[0]) | (spx.index > SKIP[1])].dropna()
ser["SP500 (date check)"] = spx[~spx.index.isin(HOL.index)]


def placebo(r, days, draws=20000):
    """Share of random same-weekday, same-year day sets whose mean return is at least the real one."""
    keys = pd.Index(list(zip(days.year, days.dayofweek))).value_counts()
    total = np.zeros(draws)
    for (y, wd), c in keys.items():
        pool = r[(r.index.year == y) & (r.index.dayofweek == wd) & ~r.index.isin(days)].values
        if len(pool) < c:
            pool = r[(r.index.year == y) & ~r.index.isin(days)].values
        pick = rng.random((draws, len(pool))).argsort(axis=1)[:, :c]   # c different days per draw
        total += pool[pick].sum(axis=1)
    return round(float((total / keys.sum() >= r.reindex(days).mean()).mean()), 4)


res = {}
for name, r in ser.items():
    r = r[r.index >= "1993-06-01"]
    pos = r.index.get_indexer(F)
    pos = pos[pos > 0]
    win = {"FOMC_day": pos, "day_before": pos - 1, "day_after": pos[pos + 1 < len(r)] + 1}
    out = {"period": f"{r.index[0].date()}..{r.index[-1].date()}"}
    for k, p in win.items():
        d = r.index[p]
        x = r.iloc[p]
        out[k] = dict(all=describe(x.values), placebo_p_same_weekday=placebo(r, d),
                      IS_1994_2010=describe(x[d < "2011"].values), OOS_2011_2026=describe(x[d >= "2011"].values))
    res[name] = out
json.dump(res, open(os.path.join(OUT, "fomc_effect.json"), "w"), indent=1)
for name, v in res.items():
    print(f"\n== {name}  {v['period']}")
    for k in ("day_before", "FOMC_day", "day_after"):
        a, i, o = v[k]["all"], v[k]["IS_1994_2010"], v[k]["OOS_2011_2026"]
        print(f"  {k:11s} n={a.get('n')} mean={a.get('mean_pct')}% t={a.get('t')} placebo_p={v[k]['placebo_p_same_weekday']}"
              f" | IS mean={i.get('mean_pct')} t={i.get('t')} | OOS mean={o.get('mean_pct')} t={o.get('t')} net={o.get('net_mean_pct')}")
