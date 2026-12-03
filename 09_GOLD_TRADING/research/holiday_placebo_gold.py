"""Is gold's holiday rise the holiday, or only the season and the year around it? A local placebo.

holiday_timing_gold.py: buying XAUUSDc at the ask at 16:00 New York on the session before the pre-holiday one (P0) and
selling at the bid at 03:00 on the session after the holiday (Q) earned +0.36% a holiday (105 holidays, 2015-2026),
against +0.04% for the same clock window over any three normal sessions in 2015-2026. That global control does not
remove two things: gold's big years (2025: +64%, so any few days then gained about +0.5%), and the turn of the year
(January +3.5% a month in GLD, calendar_effects.py), which Christmas and New Year sit next to and which carry much of
the holiday mean. So each holiday is compared here with normal windows near it in time:
  local excess   each holiday's trade minus the mean of the normal three-session windows whose middle session is
                 within W calendar days of the holiday's pre-holiday session (W = 21, 45, 90); mean excess and its t
  placebo p      one normal window drawn near each holiday (same W), 20,000 times; the share of draws whose mean is
                 at least the holidays' mean (one-sided)
  groups         all; 2015-2020; 2021-2026; without Christmas and New Year; the two alone
  leave one out  the local excess (W = 45) with each holiday type left out
The same on GLD's daily version, 2004-2014 and 2015-2026: close the day before the pre-holiday day to the close the day
after the holiday, against two-day sums of normal days near it (neither day next to a holiday).
    python3 -I holiday_placebo_gold.py [output.json]      (default results/holiday_placebo_gold.json)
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

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "holiday_placebo_gold.json")
SPLIT = pd.Timestamp("2021-01-01")
WINDOWS = (21, 45, 90)
DRAWS = 20000
YEAR_END = {"Christmas", "NewYear"}


def local_test(ev, ctl, w, seed=11):
    """ev, ctl: DataFrames with a date column `at` and a return column `r`. Events with fewer than 5 normal windows
    near them are left out."""
    rng = np.random.default_rng(seed)
    cat, cr = ctl["at"].values.astype("datetime64[D]"), ctl["r"].values
    real, excess, pools = [], [], []
    for _, e in ev.iterrows():
        near = np.abs((cat - np.datetime64(e["at"].date(), "D")).astype(int)) <= w
        pool = cr[near]
        if len(pool) < 5:
            continue
        real.append(e["r"])
        excess.append(e["r"] - pool.mean())
        pools.append(pool)
    if len(pools) < 5:
        return dict(events=len(pools))
    tot = np.zeros(DRAWS)
    for pool in pools:
        tot += pool[rng.integers(0, len(pool), DRAWS)]
    tot /= len(pools)
    m = float(np.mean(real))
    return dict(events=len(pools), holiday_mean_pct=r3(m * 100),
                nearby_normal_mean_pct=r3(np.mean([p.mean() for p in pools]) * 100),
                nearby_windows_median=int(np.median([len(p) for p in pools])),
                excess=summary(excess), placebo_p=r3((tot >= m).mean()))


def report(ev, ctl, split):
    out = {}
    sets = {"all": ev,
            "first_half": ev[ev["at"] < split],
            "second_half": ev[ev["at"] >= split],
            "without_christmas_new_year": ev[~ev["name"].isin(YEAR_END)],
            "without_christmas_new_year_first_half": ev[~ev["name"].isin(YEAR_END) & (ev["at"] < split)],
            "without_christmas_new_year_second_half": ev[~ev["name"].isin(YEAR_END) & (ev["at"] >= split)],
            "christmas_new_year_only": ev[ev["name"].isin(YEAR_END)],
            "christmas_new_year_first_half": ev[ev["name"].isin(YEAR_END) & (ev["at"] < split)],
            "christmas_new_year_second_half": ev[ev["name"].isin(YEAR_END) & (ev["at"] >= split)]}
    for label, sub in sets.items():
        out[label] = {f"within_{w}_days": local_test(sub, ctl, w) for w in WINDOWS}
    out["leave_one_holiday_out_within_45_days"] = {
        f"without {n}": local_test(ev[ev["name"] != n], ctl, 45)["excess"] for n in sorted(set(ev["name"]))}
    return out


res = {}

# 1) Exness XAUUSDc, the trade itself (after the spread)
MID, BID, ASK = matrices(30)
S = MID.index
hol = nymex_holidays("2015-08-01", "2026-12-31")
E = []
for h, name in hol.items():
    before, after = S[S < h], S[S > h]
    if len(before) >= 2 and len(after) and (h - before[-1]).days <= 4 and (after[0] - h).days <= 4:
        E.append(dict(holiday=h, name=name, P0=before[-2], P=before[-1], Q=after[0]))
E = pd.DataFrame(E)
special = set(E.P0) | set(E.P) | set(E.Q)
hd = hol.index.values
C = []
for i in range(len(S) - 2):
    a, b, c = S[i], S[i + 1], S[i + 2]
    if not ({a, b, c} & special) and (c - a).days <= 4 and not ((hd > a.to_datetime64()) & (hd < c.to_datetime64())).any():
        C.append(dict(P0=a, P=b, Q=c))
C = pd.DataFrame(C)
for frame in (E, C):
    frame["r"] = [np.log(BID.at[q, "03:00"] / ASK.at[p0, "16:00"]) for p0, q in zip(frame.P0, frame.Q)]
    frame["at"] = frame.P
E, C = E.dropna(subset=["r"]), C.dropna(subset=["r"])
res["exness_trade"] = dict(
    what="buy XAUUSDc at the ask 16:00 New York on P0, sell at the bid 03:00 on Q; log return after the spread",
    holidays=int(len(E)), normal_windows=int(len(C)), holiday_mean=summary(E.r), normal_mean=summary(C.r),
    **report(E, C, SPLIT))

# 2) GLD daily: close the day before the pre-holiday day -> close the day after the holiday
r = np.log(gld().Close).diff().dropna()
idx = r.index
pre, post = pre_holiday_days(idx), post_holiday_days(idx)
G = []
for p, name in pre.items():
    nxt = idx[idx > p]
    if len(nxt) and nxt[0] in post.index:
        G.append(dict(at=p, name=name, r=r[p] + r[nxt[0]]))
G = pd.DataFrame(G)
near_hol = set(pre.index) | set(post.index)
GC = []
for t0, t1 in zip(idx[:-1], idx[1:]):
    if t0 not in near_hol and t1 not in near_hol and (t1 - t0).days <= 4:
        GC.append(dict(at=t0, r=r[t0] + r[t1]))
GC = pd.DataFrame(GC)
gsplit = pd.Timestamp("2015-01-01")
res["gld_daily"] = dict(
    what="GLD close the day before the pre-holiday day -> close the day after the holiday; normal: two-day sums of "
         "days not next to a holiday",
    holidays=int(len(G)), normal_windows=int(len(GC)), holiday_mean=summary(G.r), normal_mean=summary(GC.r),
    **report(G, GC, gsplit))
res["halves"] = {"exness": "first_half 2015-08..2020, second_half 2021..2026-11",
                 "gld": "first_half 2004-11..2014, second_half 2015..2026"}

os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
for src in ("exness_trade", "gld_daily"):
    x = res[src]
    print(f"== {src}: {x['holidays']} holidays, {x['normal_windows']} normal windows; holiday {x['holiday_mean']}, "
          f"normal {x['normal_mean']}")
    for label in [k for k in x if k.startswith(("all", "first", "second", "without_", "christmas"))]:
        for w in WINDOWS:
            v = x[label][f"within_{w}_days"]
            print(f"  {label:28s} W{w:<3d} n {v.get('events')}  holiday {v.get('holiday_mean_pct')}  nearby "
                  f"{v.get('nearby_normal_mean_pct')}  excess {v.get('excess', {}).get('mean_pct')} "
                  f"(t {v.get('excess', {}).get('t')})  placebo p {v.get('placebo_p')}")
    print("  leave one out (W45):", {k: (v.get("mean_pct"), v.get("t")) for k, v in
                                       x["leave_one_holiday_out_within_45_days"].items()})
