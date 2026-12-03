"""Phase A2: the smallest calendar effects on 40 years of daily data (1986-2026), with a family-wise null.

Each test holds the rolled front WTI contract for ONE day (close to close) on specific days.
Holidays come from the NYMEX holiday calendar (known in advance), see calendars.py.
Cost per one-day trade: 0.07% spread + 0.014% overnight swap = 0.084%.
Direction is chosen on 1986-2005 (IS) and judged on 2006-2026 (OOS).

Family-wise null: the return series is shifted in time against the (fixed) calendar by a random offset,
all 11 tests are re-run (direction re-chosen on the shifted IS), and the BEST test's OOS t is recorded.
p_family = how often the best of 11 meaningless calendars beats the best real one.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import post_holiday_days, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
COST = 0.00084
CUT = pd.Timestamp("2006-01-01")
N_NULL = 3000
rng = np.random.default_rng(11)

# reuse the rolled daily series built in fundamentals.py (EIA rolled front to 2024-04, USO after)
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fundamentals.py")
ns = {"__file__": src_path}
exec(compile(open(src_path, encoding="utf-8").read().split("# weekly entries")[0], src_path, "exec"), ns)
rf = ns["rf"].dropna()
rf = rf[(rf.index < "2020-03-15") | (rf.index > "2020-06-15")]
from calendars import nymex_holidays  # noqa: E402
rf = rf[~rf.index.isin(nymex_holidays().index)]       # EIA sometimes prints a value on a closed day

d = rf.index
month = d.month
first_of_month = np.r_[True, month[1:] != month[:-1]]
last_of_month = np.r_[month[1:] != month[:-1], True]
pos_in_month = pd.Series(1, index=d).groupby([d.year, d.month]).cumsum().values
from_end = pd.Series(1, index=d)[::-1].groupby([d[::-1].year, d[::-1].month]).cumsum()[::-1].values
pre = d.isin(pre_holiday_days(d).index)
post = d.isin(post_holiday_days(d).index)

tests = {
    "MONDAY": d.dayofweek == 0, "TUESDAY": d.dayofweek == 1, "WEDNESDAY": d.dayofweek == 2,
    "THURSDAY": d.dayofweek == 3, "FRIDAY": d.dayofweek == 4,
    "TURN_OF_MONTH_-1_to_+3": (from_end == 1) | (pos_in_month <= 3),
    "PRE_HOLIDAY": pre,
    "POST_HOLIDAY": post,
    "FRIDAY_BEFORE_LONG_WEEKEND": (d.dayofweek == 4) & pre,
    "FIRST_DAY_OF_MONTH": first_of_month,
    "LAST_DAY_OF_MONTH": last_of_month,
}
M = np.array([np.asarray(m, bool) for m in tests.values()])
IS, OOS = np.asarray(d < CUT), np.asarray(d >= CUT)


def run(r):
    """Per test: IS mean, IS t, OOS mean, OOS t, OOS net t when trading the IS direction."""
    out = []
    for m in M:
        a, b = r[m & IS], r[m & OOS]
        side = 1.0 if a.mean() > 0 else -1.0
        net = b * side - COST
        t = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(len(x))
        out.append((a.mean(), t(a), b.mean(), t(b), net.mean(), t(net), t(np.r_[a, b])))
    return np.array(out)


r = rf.values
real = run(r)
T = pd.DataFrame(real, columns=["IS_mean", "IS_t", "OOS_mean", "OOS_t", "OOS_net_mean", "OOS_net_t", "ALL_t"],
                 index=list(tests))
for c in ("IS_mean", "OOS_mean", "OOS_net_mean"):
    T[c] = (T[c] * 100).round(3)
T = T.round(2)
T.insert(0, "OOS_n", [int((m & OOS).sum()) for m in M])
T.insert(0, "IS_n", [int((m & IS).sum()) for m in M])

# family-wise null: shift returns against the calendar
offs = rng.integers(260, len(r) - 260, N_NULL)
best_oos_net_t = np.empty(N_NULL)
best_all_abs_t = np.empty(N_NULL)
for k, o in enumerate(offs):
    x = run(np.roll(r, o))
    best_oos_net_t[k] = x[:, 5].max()
    best_all_abs_t[k] = np.abs(x[:, 6]).max()
T["p_family_OOS_net"] = [round(float((best_oos_net_t >= v).mean()), 4) for v in real[:, 5]]
T["p_family_ALL"] = [round(float((best_all_abs_t >= abs(v)).mean()), 4) for v in real[:, 6]]

T.to_csv(os.path.join(OUT, "calendar_micro.csv"))
json.dump(dict(n_null=N_NULL, null_best_oos_net_t_95pct=round(float(np.quantile(best_oos_net_t, 0.95)), 2),
               null_best_all_abs_t_95pct=round(float(np.quantile(best_all_abs_t, 0.95)), 2)),
          open(os.path.join(OUT, "calendar_micro_null.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(T.to_string())
print("95% of the time, the best of 11 meaningless calendars reaches OOS net t <",
      round(float(np.quantile(best_oos_net_t, 0.95)), 2), "and full-sample |t| <",
      round(float(np.quantile(best_all_abs_t, 0.95)), 2))
