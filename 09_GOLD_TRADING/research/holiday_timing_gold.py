"""When to buy and sell gold around a US holiday (Exness XAUUSDc, after the spread, 2015-08 .. 2026-11).

holiday_gold.py: holding gold from 19:00 New York at the start of the pre-holiday session to 03:00 after the holiday
earned +0.31% a holiday after the spread (t 2.9, 67% up; +0.21% in 2015-2020, +0.39% in 2021-2026); the same clock
window on normal days +0.02%. Here the entry and exit times move over a fixed grid, to see whether that sits on a
broad plateau (a real effect) or on a lone peak (luck), and to pick hours a person in Cairo can keep.
Sessions: P0 = the session before the pre-holiday one, P = the pre-holiday session, Q = the session after the holiday.
  entries: P0 12:00, 14:00, 15:00, 16:00, 16:30; P 19:00, 20:00, 03:00, 08:00, 11:00
  exits:   Q 19:00, 22:00, 00:00, 02:00, 03:00, 04:00, 06:00, 08:00, 10:00, 12:00, 16:00
Every cell: mean after the spread, t, share up, in 2015-2020 and 2021-2026, and the same clock window on normal days
(a session, the next one and the one after, no holiday near) as the control. The swap is not in it (the trade holds
over two to four 17:00 rolls; see the README for what that costs if the account is not swap-free).
Also the GLD daily version, close to close, over 2004-2014 (years the grid never saw): buy at the close the day before
the pre-holiday day, sell at the close the day after the holiday.
    python3 -I holiday_timing_gold.py [output.json]      (default results/holiday_timing_gold.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, post_holiday_days, pre_holiday_days  # noqa: E402
from common import OUT, gld, r3, summary  # noqa: E402
from sessions import matrices  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "holiday_timing_gold.json")
SPLIT = pd.Timestamp("2021-01-01")
MID, BID, ASK = matrices(30)
S = MID.index
ENTRIES = [("P0", "12:00"), ("P0", "14:00"), ("P0", "15:00"), ("P0", "16:00"), ("P0", "16:30"),
           ("P", "19:00"), ("P", "20:00"), ("P", "03:00"), ("P", "08:00"), ("P", "11:00")]
EXITS = [("Q", x) for x in ("19:00", "22:00", "00:00", "02:00", "03:00", "04:00", "06:00", "08:00", "10:00", "12:00", "16:00")]

hol = nymex_holidays("2015-08-01", "2026-12-31")
events = []
for h, name in hol.items():
    before, after = S[S < h], S[S > h]
    if len(before) >= 2 and len(after) and (h - before[-1]).days <= 4 and (after[0] - h).days <= 4:
        events.append(dict(holiday=h, name=name, P0=before[-2], P=before[-1], Q=after[0]))
E = pd.DataFrame(events)
special = set(E.P0) | set(E.P) | set(E.Q)
# control: three sessions in a row with no holiday among them or between them
ctl = []
for i in range(len(S) - 2):
    a, b, c = S[i], S[i + 1], S[i + 2]
    if not ({a, b, c} & special) and (c - a).days <= 4 and not any(a < h < c for h in hol.index):
        ctl.append(dict(P0=a, P=b, Q=c))
C = pd.DataFrame(ctl)


def px(frame, sess, lab):
    return frame.at[sess, lab] if sess in frame.index else np.nan


def trades(rows, ent, ex):
    out = {}
    for _, r in rows.iterrows():
        a = px(ASK, r[ent[0]], ent[1])
        b = px(BID, r[ex[0]], ex[1])
        out[r["P"]] = np.log(b / a)
    return pd.Series(out, dtype=float)


grid = {}
for ent in ENTRIES:
    for ex in EXITS:
        x = trades(E, ent, ex)
        c = trades(C, ent, ex)
        s1, s2, sa, sc = summary(x[x.index < SPLIT]), summary(x[x.index >= SPLIT]), summary(x), summary(c)
        grid[f"{ent[0]} {ent[1]} -> {ex[0]} {ex[1]}"] = dict(
            mean_pct=sa.get("mean_pct"), t=sa.get("t"), winners=sa.get("winners"), n=sa.get("n"),
            mean_2015_2020=s1.get("mean_pct"), t_2015_2020=s1.get("t"), mean_2021_2026=s2.get("mean_pct"), t_2021_2026=s2.get("t"),
            control_mean_pct=sc.get("mean_pct"), excess_pct=r3((sa.get("mean_pct") or 0) - (sc.get("mean_pct") or 0)))
res = {"holidays": int(len(E)), "first": str(E.holiday.iloc[0].date()), "last": str(E.holiday.iloc[-1].date()),
       "control_windows": int(len(C)), "grid": grid}
pos_both = [k for k, v in grid.items() if (v["mean_2015_2020"] or -1) > 0 and (v["mean_2021_2026"] or -1) > 0]
res["cells_positive_in_both_halves"] = f"{len(pos_both)} of {len(grid)}"
res["cells_with_t_over_2"] = f"{sum((v['t'] or 0) > 2 for v in grid.values())} of {len(grid)}"

# by year and by holiday for the cell a person in Cairo can keep: P0 16:00 New York (23:00 Cairo) -> Q 03:00 (10:00)
key = (("P0", "16:00"), ("Q", "03:00"))
x = trades(E, *key)
res["cairo_friendly_P0_16:00_to_Q_03:00"] = dict(
    by_year={str(y): dict(n=int(len(g)), sum_pct=r3(g.sum() * 100), winners=r3((g > 0).mean())) for y, g in x.groupby(x.index.year)},
    by_holiday={n: summary(x[E.set_index("P").name.reindex(x.index) == n]) for n in sorted(set(E.name))},
    worst_pct=r3(x.min() * 100), best_pct=r3(x.max() * 100))

# GLD daily, 2004-2014 and 2015-2026: close the day before the pre-holiday day -> close the day after the holiday
r = np.log(gld().Close).diff().dropna()
idx = r.index
pre, post = pre_holiday_days(idx), post_holiday_days(idx)
two = {}
for p in pre.index:
    q = idx[idx > p]
    hs = [h for h in hol.index.union(nymex_holidays("2004-01-01", "2015-07-31").index) if h > p]
    if not len(q) or not hs or q[0] not in post.index:
        continue
    two[p] = r.get(p, np.nan) + r.get(q[0], np.nan)
two = pd.Series(two).dropna()
ctl_two = (r + r.shift(-1)).iloc[::2]
res["gld_daily_two_days_around_the_holiday"] = dict(
    y2004_2014=summary(two[two.index < "2015-01-01"]), y2015_2026=summary(two[two.index >= "2015-01-01"]),
    any_two_days_2004_2026=summary(ctl_two))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1, default=str))
