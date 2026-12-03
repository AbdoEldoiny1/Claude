"""The holiday effect in gold: is it there, where on the clock is it, and can the cent account trade it?

calendar_effects.py found in GLD (2004-2026): the last trading day before a CME/NYSE holiday +0.17% (other days
+0.04%), placebo p 0.07; the first day after +0.26%, p 0.002, both halves. GLD's day after a holiday also holds the
holiday itself (gold keeps trading on most US holidays while the NYSE is shut), so the clock has to sort it out.
1) daily GLD: the pre-holiday day and the day after, by holiday, early-close sessions (Dec 24, Jul 3) apart from the
   others, and the two-day sum, in 2004-2014 and 2015-2026.
2) Exness XAUUSDc (2015-08 .. 2026-11), New York clock: the average path in 30-minute steps over the pre-holiday
   session (18:00 the evening before -> 16:59), the holiday (16:59 -> the next session's first quote, which takes in
   whatever trading the holiday has) and the session after, each step minus the same step on normal sessions.
3) a fixed list of trade windows, after the spread (in at the ask, out at the bid), with the same clock window on
   normal sessions as the control and the gap's shuffle p (two-sided); a window that holds over the 17:00 roll pays a
   swap, not counted here.
    python3 -I holiday_gold.py [output.json]      (default results/holiday_gold.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, post_holiday_days, pre_holiday_days  # noqa: E402
from common import OUT, exness_minutes, gld, r3, shuffle_p, summary  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "holiday_gold.json")
SPLIT = pd.Timestamp("2021-01-01")
EARLY = {(12, 24), (7, 3)}
res = {}

# 1) daily GLD ---------------------------------------------------------------------------------------------------
r = np.log(gld().Close).diff().dropna()
idx = r.index
pre, post = pre_holiday_days(idx), post_holiday_days(idx)
normal = r.drop(pre.index.union(post.index))


def halves_daily(days):
    d = pd.DatetimeIndex(days)
    return dict(all=summary(r.reindex(d)), y2004_2014=summary(r.reindex(d[d < "2015-01-01"])),
                y2015_2026=summary(r.reindex(d[d >= "2015-01-01"])))


early = [d for d in pre.index if (d.month, d.day) in EARLY]
res["1_daily_gld"] = dict(
    normal_days=dict(all=summary(normal), y2004_2014=summary(normal[:"2014"]), y2015_2026=summary(normal["2015":])),
    pre_holiday_all=halves_daily(pre.index), pre_holiday_early_close=halves_daily(early),
    pre_holiday_full_session=halves_daily([d for d in pre.index if (d.month, d.day) not in EARLY]),
    post_holiday=halves_daily(post.index),
    two_day_sum=dict(all=summary([r.get(a, np.nan) + r.get(b, np.nan) for a, b in zip(pre.index, post.index)])),
    by_holiday={h: dict(pre=summary(r.reindex(pre[pre == h].index)), post=summary(r.reindex(post[post == h].index)))
                for h in sorted(set(pre.values))})

# 2) Exness path ---------------------------------------------------------------------------------------------------
m = exness_minutes()
ny = pd.DatetimeIndex(m.ny)
T = ny.values
BO, AO, BC, AC = m.bo.values, m.ao.values, m.bc.values, m.ac.values


def at(t, stale=5):
    j = int(np.searchsorted(T, np.datetime64(t)))
    return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else -1


def last_before(t, stale=10):
    j = int(np.searchsorted(T, np.datetime64(t))) - 1
    return j if j >= 0 and T[j] >= np.datetime64(t - pd.Timedelta(minutes=stale)) else -1


sess = pd.DatetimeIndex(sorted(set((ny + pd.Timedelta(hours=6)).normalize())))
sess = sess[sess.dayofweek < 5]
STEPS = [pd.Timedelta(hours=-6, minutes=30 * k) for k in range(46)]          # 18:00 the evening before .. 16:30
LABELS = [f"{(18 + k // 2) % 24:02d}:{30 * (k % 2):02d}" for k in range(46)] + ["16:59"]


def prices(d):
    """bid/ask at each 30-minute step of session d and at its 16:59 close (NaN where no quote)."""
    b, a = [], []
    for st in STEPS:
        j = at(d + st)
        b.append(BO[j] if j >= 0 else np.nan)
        a.append(AO[j] if j >= 0 else np.nan)
    j = last_before(d + pd.Timedelta(hours=17))
    b.append(BC[j] if j >= 0 else np.nan)
    a.append(AC[j] if j >= 0 else np.nan)
    return np.array(b), np.array(a)


B, A = {}, {}
for d in sess:
    B[d], A[d] = prices(d)
B = pd.DataFrame(B, index=LABELS).T
A = pd.DataFrame(A, index=LABELS).T
MID = (B + A) / 2
STEP_RET = np.log(MID).diff(axis=1).iloc[:, 1:]

hol = nymex_holidays("2015-08-01", "2026-12-31")
P, Q, HN = [], [], []
for h, name in hol.items():
    before, after = sess[sess < h], sess[sess > h]
    if len(before) and len(after) and (h - before[-1]).days <= 4 and (after[0] - h).days <= 4:
        P.append(before[-1]), Q.append(after[0]), HN.append(name)
P, Q = pd.DatetimeIndex(P), pd.DatetimeIndex(Q)
special = set(P) | set(Q)
NORMAL = pd.DatetimeIndex([d for d in sess if d not in special])
full_P = pd.DatetimeIndex([p for p in P if (p.month, p.day) not in EARLY])


def excess_path(days):
    ev = STEP_RET.reindex(days).mean()
    base = STEP_RET.reindex(NORMAL).mean()
    return {k: dict(event_pct=r3(ev[k] * 100), normal_pct=r3(base[k] * 100), cumulative_excess_pct=r3((ev - base).loc[:k].sum() * 100))
            for k in STEP_RET.columns}


# the holiday itself: pre-holiday close (16:59) -> first quote of the session after (from 18:00 on the holiday evening)
def holiday_gap(p, q):
    jp = last_before(p + pd.Timedelta(hours=17), stale=600)
    jq = at(q - pd.Timedelta(hours=6), stale=60 * 30)
    if jp < 0 or jq < 0:
        return np.nan
    return np.log((BO[jq] + AO[jq]) / (BC[jp] + AC[jp]))


gaps = pd.Series([holiday_gap(p, q) for p, q in zip(P, Q)], index=P)
norm_gap = pd.Series([holiday_gap(d, n) for d, n in zip(NORMAL[:-1], NORMAL[1:]) if (n - d).days == 1 and d.dayofweek < 4],
                     dtype=float)
res["2_exness_path"] = dict(
    holidays=int(len(P)), first=str(P[0].date()), last=str(P[-1].date()),
    pre_holiday_full_sessions_excess=excess_path(full_P),
    post_holiday_sessions_excess=excess_path(Q),
    holiday_gap_close_to_next_open=dict(holidays=summary(gaps), normal_overnight_break=summary(norm_gap),
                                        shuffle_p=shuffle_p(gaps.dropna(), norm_gap.dropna())))


# 3) trade windows ----------------------------------------------------------------------------------------------
def trade(d_in, lab_in, d_out, lab_out):
    a, b = A.at[d_in, lab_in] if d_in in A.index else np.nan, B.at[d_out, lab_out] if d_out in B.index else np.nan
    return np.log(b / a)


WIN = {  # name: (entry session, entry clock, exit session, exit clock); P = pre-holiday session, Q = the one after
    "pre_whole_18:00_to_16:59": ("P", "18:00", "P", "16:59"),
    "pre_19:00_to_16:59": ("P", "19:00", "P", "16:59"),
    "pre_asia_18:00_to_03:00": ("P", "18:00", "P", "03:00"),
    "pre_19:00_to_03:00": ("P", "19:00", "P", "03:00"),
    "pre_03:00_to_16:59": ("P", "03:00", "P", "16:59"),
    "pre_08:00_to_13:30": ("P", "08:00", "P", "13:30"),
    "pre_11:00_to_14:30_oil_window": ("P", "11:00", "P", "14:30"),
    "pre_19:00_to_post_03:00_over_the_holiday": ("P", "19:00", "Q", "03:00"),
    "pre_16:00_to_post_03:00_over_the_holiday": ("P", "16:00", "Q", "03:00"),
    "post_whole_18:00_to_16:59": ("Q", "18:00", "Q", "16:59"),
    "post_19:00_to_03:00": ("Q", "19:00", "Q", "03:00"),
}
out = {}
for name, (s_in, l_in, s_out, l_out) in WIN.items():
    ev = []
    for p, q in zip(P, Q):
        if (p.month, p.day) in EARLY and s_in == "P" and s_out == "P" and l_out in ("16:59", "14:30", "13:30"):
            continue                                            # early-close sessions have no afternoon
        d_in, d_out = (p if s_in == "P" else q), (p if s_out == "P" else q)
        ev.append((p, trade(d_in, l_in, d_out, l_out)))
    ev = pd.Series(dict(ev), dtype=float)
    # control: the same clock window on normal sessions (P -> Q becomes a session -> the next one)
    ctl = []
    for i, d in enumerate(NORMAL[:-1]):
        n = NORMAL[i + 1]
        if s_in != s_out and (n - d).days != 1:
            continue
        ctl.append((d, trade(d, l_in, n if s_in != s_out else d, l_out)))
    ctl = pd.Series(dict(ctl), dtype=float)
    e1, e2 = ev[ev.index < SPLIT], ev[ev.index >= SPLIT]
    out[name] = dict(holidays=summary(ev), y2015_2020=summary(e1), y2021_2026=summary(e2), control_normal=summary(ctl),
                     gap_shuffle_p=shuffle_p(ev.dropna(), ctl.dropna()))
res["3_trades_after_spread"] = out
res["3_by_holiday_pre_19:00_to_post_03:00"] = {
    h: summary([trade(p, "19:00", q, "03:00") for p, q, n in zip(P, Q, HN) if n == h]) for h in sorted(set(HN))}
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "2_exness_path"}, indent=1, default=str))
