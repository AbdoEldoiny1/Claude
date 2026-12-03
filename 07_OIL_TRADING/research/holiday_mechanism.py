"""Why does oil rise before exchange holidays? Closure, or holiday mood?

Columbus Day (2nd Monday of October) and Veterans Day (November 11) are US federal holidays: banks and the bond
market shut, but NYMEX and the stock market stay OPEN. If oil also rises on the trading day before them, the effect
is about holiday mood and thin desks; if it does not, it is about the exchange closing (squaring positions before
a long closure, which is what our trade bets on).
Same six oil series, costs and same-year placebo as holiday_effect.py. Veterans Day on a weekend is skipped.

Second check: if it is about the closure, the rise should be bigger when the exchange stays shut longer.
Closure = calendar days with no session between the pre-holiday day and the next trading day:
1 (a mid-week holiday) vs 3 or more (long weekends, Thanksgiving).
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
describe, placebo_p, pre_holiday_days, OUT = ns["describe"], ns["placebo_p"], ns["pre_holiday_days"], ns["OUT"]

from pandas.tseries.holiday import USColumbusDay  # noqa: E402

columbus = list(USColumbusDay.dates("1986-01-01", "2026-12-31"))
veterans = [pd.Timestamp(y, 11, 11) for y in range(1986, 2027) if pd.Timestamp(y, 11, 11).dayofweek < 5]
groups = {"pre_Columbus_Day": columbus, "pre_Veterans_Day": veterans}

ser, uso, raw, carry = ns["load"]()
res = {}
for name, r in ser.items():
    out = {"period": f"{r.index[0].date()}..{r.index[-1].date()}",
           "pre_exchange_holiday": describe(r.reindex(pre_holiday_days(r.index).index).dropna().values)}
    both = []
    for g, hd in groups.items():
        days = []
        for h in hd:
            if h <= r.index[0] or h > r.index[-1]:
                continue
            j = r.index.searchsorted(h) - 1                          # last trading day before the bank holiday
            if j >= 1 and (h - r.index[j]).days <= 4:
                days.append(r.index[j])
        days = pd.DatetimeIndex(sorted(set(days)))
        both += list(days)
        out[g] = dict(describe(r.reindex(days).dropna().values), placebo_p=placebo_p(r, days, draws=5000))
    both = pd.DatetimeIndex(sorted(set(both)))
    out["pre_bank_holiday_both"] = dict(describe(r.reindex(both).dropna().values), placebo_p=placebo_p(r, both, draws=5000))
    ph = pre_holiday_days(r.index)
    x = r.reindex(ph.index).dropna()
    nxt = r.index[np.minimum(r.index.searchsorted(x.index, side="right"), len(r) - 1)]
    shut = pd.Series((nxt - x.index).days - 1, index=x.index)
    out["closure_1_day"] = describe(x[shut == 1].values)
    out["closure_3plus_days"] = describe(x[shut >= 3].values)
    a, b = x[shut >= 3], x[shut == 1]
    out["long_minus_short_t"] = round(float((a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))), 2)
    # third check (added later): when the pre-holiday session is a short one (Dec 24, Jul 3 close early), is the rise
    # in it, or in the full session before it?
    early = [P for P in x.index if (P.month, P.day) in {(12, 24), (7, 3)}]
    full = [P for P in x.index if (P.month, P.day) not in {(12, 24), (7, 3)}]
    prev = lambda days: r.iloc[[r.index.get_loc(P) - 1 for P in days if r.index.get_loc(P) >= 1]].values
    out["early_close_pre_holiday_day"] = describe(x.reindex(early).values)
    out["full_session_before_it"] = describe(prev(early))
    out["normal_pre_holiday_day"] = describe(x.reindex(full).values)
    out["full_session_before_a_normal_one"] = describe(prev(full))
    res[name] = out
json.dump(res, open(os.path.join(OUT, "holiday_mechanism.json"), "w"), indent=1)
for name, v in res.items():
    e, b = v["pre_exchange_holiday"], v["pre_bank_holiday_both"]
    print(f"{name:24s} exchange holidays: n={e['n']} mean={e['mean_pct']}% t={e['t']} | bank-only holidays: n={b['n']} "
          f"mean={b['mean_pct']}% t={b['t']} p={b['placebo_p']} (Columbus {v['pre_Columbus_Day']['mean_pct']}%, "
          f"Veterans {v['pre_Veterans_Day']['mean_pct']}%)")
print("\nBy closure length (pre-holiday day only):")
for name, v in res.items():
    a, b = v["closure_3plus_days"], v["closure_1_day"]
    print(f"{name:24s} shut 3+ days: n={a['n']} mean={a['mean_pct']}% t={a['t']} | shut 1 day: n={b['n']} mean={b['mean_pct']}% "
          f"t={b['t']} | difference t={v['long_minus_short_t']}")
