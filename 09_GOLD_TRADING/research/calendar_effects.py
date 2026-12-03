"""Calendar effects in gold, daily (GLD close to close, 16:00 New York), 2004-11 .. 2026-12.

Every effect and window below is fixed before looking (the usual ones from the stock and commodity literature, plus
gold's own futures dates). For each: mean daily return on the effect's days, t, share of up days, a placebo p-value
(one-sided: random days with the same weekday and year as each real day, 20,000 draws) and the same in 2004-2014
(the first half) and 2015-2026 (the second half, the years the Exness data covers). An effect counts only if it is
there in both halves.
  day_of_week          each weekday against the other four (shuffle p, two-sided)
  pre_holiday          last trading day before a CME/NYSE holiday (the oil edge); post_holiday the first day after
  turn_of_month        last trading day of the month and the first three of the next
  month_of_year        each calendar month (one value per year: about 21 cases each, weak)
  fomc                 day before a scheduled FOMC decision, the day itself (statement 14:00, before GLD's close), day after
  nfp                  employment report Friday (by the BLS rule: the third Friday after the week holding the 12th)
  options_expiry       COMEX gold options' last trading day (4th last business day of the month) and the 3 days before it
  pre_first_notice     the 5 trading days before first notice day of GC's active months (last business day of Jan, Mar,
                       May, Jul, Sep, Nov), when futures longs roll, against the same days of the other months
  quarter_end          last trading day of March, June, September, December
    python3 -I calendar_effects.py [output.json]      (default results/calendar_effects.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, post_holiday_days, pre_holiday_days  # noqa: E402
from common import DATA, OUT, gld, placebo_same_weekday_year, r3, shuffle_p, summary  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "calendar_effects.json")
r = np.log(gld().Close).diff().dropna()
idx = r.index
HALVES = (("all", None, None), ("y2004_2014", None, "2014-12-31"), ("y2015_2026", "2015-01-01", None))


def part(days, lo, hi):
    d = pd.DatetimeIndex(days)
    if lo:
        d = d[d >= lo]
    if hi:
        d = d[d <= hi]
    return d


def test(days, placebo=True):
    days = pd.DatetimeIndex(sorted(set(d for d in days if d in idx)))
    out = {}
    for name, lo, hi in HALVES:
        d = part(days, lo, hi)
        rr = r.loc[(r.index >= (lo or r.index[0])) & (r.index <= (hi or r.index[-1]))]
        s = summary(r.loc[d])
        if placebo and len(d) >= 5:
            s["placebo_p_one_sided"] = placebo_same_weekday_year(rr, d)
        s["other_days_mean_pct"] = r3(rr.drop(d).mean() * 100)
        out[name] = s
    return out


res = {"series": "GLD daily log returns, close to close (16:00 New York)", "first": str(idx[0].date()), "last": str(idx[-1].date()),
       "all_days": {n: summary(r.loc[part(idx, lo, hi)]) for n, lo, hi in HALVES}}

# day of week (two-sided shuffle against the other weekdays)
dow = {}
for k, nm in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday"]):
    dow[nm] = {}
    for name, lo, hi in HALVES:
        rr = r.loc[part(idx, lo, hi)]
        a, b = rr[rr.index.dayofweek == k], rr[rr.index.dayofweek != k]
        dow[nm][name] = dict(**summary(a), shuffle_p_two_sided=shuffle_p(a, b))
res["day_of_week"] = dow

pre = pre_holiday_days(idx)
post = post_holiday_days(idx)
res["pre_holiday"] = test(pre.index)
res["pre_holiday_by_holiday"] = {h: summary(r.reindex(pre[pre == h].index)) for h in sorted(set(pre.values))}
res["post_holiday"] = test(post.index)

ym = pd.Series(idx, index=idx).groupby([idx.year, idx.month])
last_day = pd.DatetimeIndex(ym.max().values)
first3 = pd.DatetimeIndex(np.concatenate([g.values[:3] for _, g in ym]))
res["turn_of_month"] = dict(last_day=test(last_day), first_three_days=test(first3), window_minus1_to_plus3=test(last_day.union(first3)))
res["quarter_end"] = test(last_day[last_day.month.isin([3, 6, 9, 12])])

mo = {}
monthly = r.groupby([idx.year, idx.month]).sum()
for mth in range(1, 13):
    mo[str(mth)] = {}
    for name, lo, hi in HALVES:
        y0, y1 = (int(lo[:4]) if lo else 0), (int(hi[:4]) if hi else 9999)
        x = monthly[(monthly.index.get_level_values(0) >= y0) & (monthly.index.get_level_values(0) <= y1)]
        a, b = x[x.index.get_level_values(1) == mth], x[x.index.get_level_values(1) != mth]
        mo[str(mth)][name] = dict(**summary(a), shuffle_p_two_sided=shuffle_p(a, b))
res["month_of_year_monthly_returns"] = mo

F = pd.DatetimeIndex(pd.read_csv(os.path.join(DATA, "fomc_dates.csv"), parse_dates=["announcement_day"]).announcement_day)
F = F[(F >= idx[0]) & (F <= idx[-1])]
pos = idx.searchsorted(F)
fday = idx[[p for p, d in zip(pos, F) if p < len(idx) and idx[p] == d]]
fpos = idx.get_indexer(fday)
res["fomc"] = dict(day_before=test(idx[fpos - 1]), fomc_day=test(fday), day_after=test(idx[[p + 1 for p in fpos if p + 1 < len(idx)]]))


def nfp_dates(y0, y1):
    """BLS rule: released the third Friday after the end (Saturday) of the week holding the 12th. Holidays and shutdowns
    move a few of them; those days are simply dropped when they are not trading days."""
    out = []
    for per in pd.period_range(f"{y0}-01", f"{y1}-12", freq="M"):
        d12 = pd.Timestamp(per.year, per.month, 12)
        sat = d12 + pd.Timedelta(days=(5 - d12.dayofweek) % 7)
        out.append(sat + pd.Timedelta(days=6 + 14))           # Friday after that Saturday is +6; third is +20
    return pd.DatetimeIndex(out)


res["nfp_friday"] = test(nfp_dates(2004, 2026))

bdays = pd.bdate_range(idx[0], idx[-1] + pd.Timedelta(days=40))
bdays = bdays[~bdays.isin(nymex_holidays().index)]
bym = pd.Series(bdays, index=bdays).groupby([bdays.year, bdays.month])
exp4 = pd.DatetimeIndex([g.values[-4] for _, g in bym if len(g) >= 4])
win = pd.DatetimeIndex(np.concatenate([idx[max(0, p - 3):p + 1] for p in idx.get_indexer(exp4[exp4.isin(idx)])]))
res["options_expiry"] = dict(expiry_day=test(exp4), expiry_and_3_days_before=test(win))

fnd = pd.DatetimeIndex([g.values[-1] for (y, mth), g in bym if mth in (1, 3, 5, 7, 9, 11)])
oth = pd.DatetimeIndex([g.values[-1] for (y, mth), g in bym if mth in (2, 4, 6, 8, 10, 12)])
roll = lambda ends: pd.DatetimeIndex(np.concatenate([idx[max(0, p - 5):p] for p in idx.get_indexer(ends[ends.isin(idx)])]))  # noqa: E731
res["pre_first_notice"] = dict(five_days_before_active_month_fnd=test(roll(fnd)), same_days_other_months=test(roll(oth)))

res["reading"] = (
    "Pre-holiday day +0.17% (other days +0.03%), the same in both halves (+0.17%, +0.17%), placebo p 0.07 overall "
    "(0.24 and 0.09 in each half alone): there, but weaker than in oil. The day after a holiday +0.26%, p 0.002, both "
    "halves, but GLD's day after a holiday also holds the holiday itself, when gold trades and the NYSE does not "
    "(holiday_gold.py sorts it out on the clock). Friday +0.16% in 2004-2014, +0.05% in 2015-2026: fading, like "
    "oil's. First three days of the month: nothing in 2004-2014 (-0.00%), +0.17% (p 0.001) in 2015-2026: only "
    "recent, fails the both-halves rule. January +3.5% a month, up in both halves (+3.0%, +3.9%; 15 of 22 years), "
    "but 12 months were tested, so its p of 0.008 is about 0.1 after the count. The autumn effect of the literature "
    "(Baur 2013: September and November strong) did not last after it was published: -1.2% and -1.6% in 2015-2026. "
    "FOMC days, employment-report Fridays, options expiry, the futures roll before first notice: nothing in both halves.")
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
