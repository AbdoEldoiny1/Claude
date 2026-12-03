"""When does the pre-holiday rise happen? Two long daily series split the trade into pieces (P = last session before a
NYMEX holiday, P-1 = the session before it; the strategy buys at the P-1 settlement and sells at the P settlement).

A) WTI front future, Yahoo CL=F daily, 2000-2026. Close = the 14:30 New York settlement; Open = the evening reopen
   (18:00 New York; checked against the hourly bars: same price on 79% of days, median difference 0.00%).
     after_settle : settlement P-1 -> reopen that evening      (the 2.5 hours right after the strategy buys)
     session      : reopen -> settlement P                     (the rest of the trade)
   Days where the continuous contract switches month (the day after the last trading day) are left out.
B) USO (oil ETF, New York stock hours 09:30-16:00), 2006-2026.
     P-1 day : open -> close of P-1      night : close P-1 -> open P      P day : open -> close of P
     after   : close P -> close of the first session after the holiday (is the rise given back?)
Each piece vs the same piece on all other days, with a placebo: random days from the same years (20,000 draws).
Context: the hourly view (holiday_hourly.py, ~21 events in 2024-2026) put half the rise in the hour after the P-1
settlement and the rest in the last hours before the P settlement. This checks that on 20+ years.
    python3 holiday_timing.py [output.json]      (default results/holiday_timing.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "holiday_timing.json")
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-15"))       # negative prices and the USO restructuring
rng = np.random.default_rng(11)


def load(name):
    d = pd.read_csv(os.path.join(DATA, name), parse_dates=["Date"]).set_index("Date").sort_index()
    d = d[(d.Open > 0) & (d.Close > 0)]
    return d[~d.index.isin(nymex_holidays().index)]


def placebo_p(x, days, draws=20000):
    """Share of same-year random-day sets whose mean is at least the event mean (one-sided)."""
    x = x.dropna()
    days = days[days.isin(x.index)]
    counts = pd.Index(days.year).value_counts()
    tot = np.zeros(draws)
    for y, c in counts.items():
        pool = x[x.index.year == y].values
        pick = np.argsort(rng.random((draws, len(pool))), axis=1)[:, :c]
        tot += pool[pick].sum(axis=1)
    return round(float((tot / counts.sum() >= x.reindex(days).mean()).mean()), 4)


def stats(v):
    v = np.asarray(v.dropna(), float)
    if len(v) < 5:
        return dict(n=int(len(v)))
    return dict(n=int(len(v)), mean_pct=round(float(v.mean() * 100), 3), median_pct=round(float(np.median(v) * 100), 3),
                win=round(float((v > 0).mean()), 3), t=round(float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))), 2))


def report(pieces, pre, blocks):
    out = {}
    for k, x in pieces.items():
        x = x[(x.index < SKIP[0]) | (x.index > SKIP[1])].replace([np.inf, -np.inf], np.nan).dropna()
        ev = x.reindex(pre).dropna()
        other = x[~x.index.isin(pre)]
        row = dict(pre_holiday=stats(ev), other_days=stats(other), placebo_p=placebo_p(x, ev.index))
        for b, (a, z) in blocks.items():
            row[b] = stats(ev.loc[a:z])
        out[k] = row
    return out


res = {}
# A) CL=F daily ---------------------------------------------------------------------------------------------------------
cl = load("CLF_1d.csv")
tdays = cl.index
hol = nymex_holidays("1999-01-01", "2027-12-31").index
bd = pd.bdate_range("1999-01-01", "2027-12-31")
bd = bd[~bd.isin(hol)]
switch = []                                                     # session after each last trading day
for per in pd.period_range("2000-08", "2026-12", freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = bd[bd < d25]
    ltd = prior[-3] if d25 in bd else prior[-4]
    switch.append(bd[bd.get_loc(ltd) + 1])
switch = pd.DatetimeIndex(switch)
prev_close = cl.Close.shift(1)
same_contract = ~cl.index.isin(switch)
pieces_cl = {
    "after_settle (settle P-1 -> reopen)": np.log(cl.Open / prev_close).where(same_contract),
    "session (reopen -> settle P)": np.log(cl.Close / cl.Open),
    "whole trade (settle -> settle)": np.log(cl.Close / prev_close).where(same_contract),
}
# a broken open (open far outside the day's range of moves) would split the day wrongly: drop |gap| > 8%
bad = np.log(cl.Open / prev_close).abs() > 0.08
for k in pieces_cl:
    pieces_cl[k] = pieces_cl[k].where(~bad)
pre_cl = pre_holiday_days(tdays).index
res["A_CLF_daily_2000_2026"] = report(pieces_cl, pre_cl, {"y2000_2005": ("2000", "2005"), "y2006_2015": ("2006", "2015"),
                                                          "y2016_2026": ("2016", "2026")})
res["A_CLF_daily_2000_2026"]["left_out_bad_open_days"] = int(bad.sum())

# B) USO daily ----------------------------------------------------------------------------------------------------------
u = load("USO_1d.csv")
uprev = u.Close.shift(1)
nxt = u.Close.shift(-1)
pieces_u = {
    "P-1 day (open -> close of the session before)": np.log(u.Close / u.Open).shift(1),
    "night (close P-1 -> open P)": np.log(u.Open / uprev),
    "P day (open -> close of P)": np.log(u.Close / u.Open),
    "close to close P": np.log(u.Close / uprev),
    "after the holiday (close P -> next close)": np.log(nxt / u.Close),
}
pre_u = pre_holiday_days(u.index).index
res["B_USO_daily_2006_2026"] = report(pieces_u, pre_u, {"y2006_2015": ("2006", "2015"), "y2016_2026": ("2016", "2026")})

os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for part, rows in res.items():
    print("==", part)
    for k, v in rows.items():
        if not isinstance(v, dict):
            print("  ", k, v)
            continue
        e, o = v["pre_holiday"], v["other_days"]
        blocks = " | ".join(f"{b}: {s.get('mean_pct')} (t {s.get('t')})" for b, s in v.items() if b.startswith("y"))
        print(f"  {k:48s} pre n={e['n']} mean={e['mean_pct']}% win={e['win']} t={e['t']} | other {o['mean_pct']}%"
              f" | placebo p={v['placebo_p']} | {blocks}")
