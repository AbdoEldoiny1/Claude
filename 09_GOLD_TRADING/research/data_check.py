"""Checks on the gold data before any test.

1) daily: GLD against GC=F (correlation of daily returns; the price ratio, which drifts down by GLD's 0.40% fee a
   year), yearly returns of GLD.
2) Exness XAUUSDc minutes: months and which feed, minutes per month, the spread by year (in $ and in % of the price),
   the spread by New York hour (last two years), when the market is shut each day and each weekend, and the 16:00 New
   York mid against GLD's 16:00 close (correlation of daily returns, so the two are the same gold).
    python3 -I data_check.py [output.json]      (default results/data_check.json)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EXNESS, OUT, exness_minutes, gc_front, gld, r3  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "data_check.json")
res = {}

g, f = gld(), gc_front()
rg = np.log(g.Close).diff().dropna()
rf = np.log(f.Close).diff()
both = pd.concat([rg.rename("gld"), rf.rename("gc")], axis=1, sort=True).dropna()
ratio = (f.Close / g.Close).dropna()
res["1_daily"] = dict(
    gld=dict(first=str(g.index[0].date()), last=str(g.index[-1].date()), days=int(len(g)), last_close=r3(g.Close.iloc[-1])),
    gc_front=dict(first=str(f.index[0].date()), last=str(f.index[-1].date()), days=int(len(f)), last_close=r3(f.Close.iloc[-1])),
    correlation_daily_returns=r3(both.gld.corr(both.gc)),
    gc_over_gld_ratio_by_year={str(y): r3(x.median()) for y, x in ratio.groupby(ratio.index.year)},
    gld_yearly_return_pct={str(y): r3((np.exp(x.sum()) - 1) * 100) for y, x in rg.groupby(rg.index.year)})

files = sorted(glob.glob(os.path.join(EXNESS, "days", "*_BID.parquet")))
if files:
    m = exness_minutes()
    m["mid"] = (m.bc + m.ac) / 2
    m["spr"] = m.ac - m.bc
    src = {os.path.basename(p)[:7]: open(p).read().strip() for p in sorted(glob.glob(os.path.join(EXNESS, "days", "*_SOURCE.txt")))}
    per = m.groupby(m.ts.dt.to_period("M"))
    months = {str(k): dict(minutes=int(len(x)), feed=src.get(str(k)), median_spread=r3(x.spr.median())) for k, x in per}
    yr = m.groupby(m.ts.dt.year)
    spread_year = {str(y): dict(median_usd=r3(x.spr.median()), p90_usd=r3(x.spr.quantile(0.9)),
                                median_pct_of_price=r3((x.spr / x.mid).median() * 100), mid_median=r3(x.mid.median()))
                   for y, x in yr}
    last2 = m[m.ts >= m.ts.max() - pd.Timedelta(days=730)]
    by_hour = last2.groupby(last2.ny.dt.hour).spr.median().round(3).to_dict()
    p90_hour = last2.groupby(last2.ny.dt.hour).spr.quantile(0.9).round(3).to_dict()
    # hours with quotes, by New York clock: share of weekdays with at least one minute in each hour
    wk = last2[last2.ny.dt.dayofweek < 5]
    cover = (wk.groupby([wk.ny.dt.normalize(), wk.ny.dt.hour]).size().unstack().notna().mean().round(2).to_dict())
    # weekend: last quote on Friday and first on Sunday, New York clock (median over weekends)
    fri = m[m.ny.dt.dayofweek == 4].groupby(m.ny.dt.normalize()).ny.max()
    sun = m[m.ny.dt.dayofweek == 6].groupby(m.ny.dt.normalize()).ny.min()
    # 16:00 New York mid vs GLD close
    t = m.set_index("ny").mid
    at16 = t[(t.index.hour == 15) & (t.index.minute >= 55)].groupby(t[(t.index.hour == 15) & (t.index.minute >= 55)].index.normalize()).last()
    x = pd.concat([np.log(at16).diff().rename("exness"), rg.rename("gld")], axis=1, sort=True).dropna()
    res["2_exness"] = dict(
        first=str(m.ts.iloc[0]), last=str(m.ts.iloc[-1]), minutes=int(len(m)), months=months,
        spread_by_year=spread_year, spread_median_by_new_york_hour_last_2_years=by_hour,
        spread_p90_by_new_york_hour_last_2_years=p90_hour,
        share_of_weekdays_with_quotes_by_new_york_hour_last_2_years=cover,
        friday_last_quote_new_york_median=str((fri - fri.index).median()),
        sunday_first_quote_new_york_median=str((sun - sun.index).median()),
        exness_1600_vs_gld_close=dict(days=int(len(x)), correlation=r3(x.exness.corr(x.gld)),
                                      median_abs_gap_pct=r3((x.exness - x.gld).abs().median() * 100)))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: (v if k != "2_exness" else {kk: vv for kk, vv in v.items() if kk != "months"}) for k, v in res.items()}, indent=1, default=str))
