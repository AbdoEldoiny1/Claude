"""Gold during the day, on the cent account's own quotes (Exness XAUUSDc minute bid/ask, 2015-08 .. 2026-11).

Gold trades almost round the clock: Sunday 18:00 to Friday 17:00 New York, with a one-hour break 17:00-18:00 each
day. A "session" here runs 18:00 -> 16:59 New York and is named by the day it ends. Prices are taken at the first
minute of each clock time (within 5 minutes; else missing). Mid = (bid + ask) / 2; a trade buys at the ask and sells
at the bid, so it pays the real spread of that moment. Halves: 2015-08 .. 2020-12 (chosen on) and 2021-01 .. 2026-11.
1) hour of day (New York clock): mean mid return of each hour, t, share up, both halves.
2) sessions: Asia 18:00->03:00, London 03:00->08:00, New York morning 08:00->12:00 (COMEX opens 08:20, US data at
   08:30), New York afternoon 12:00->16:59 (COMEX settles 13:30); mid and the trade after the spread.
3) every "buy at hour a, sell at hour b the same session" pair (a before b, whole hours): the best by t in the first
   half, and how it does in the second; how many pairs are positive after the spread in both halves.
4) the London fixes (LBMA gold price auctions at 10:30 and 15:00 London): 30 and 60 minutes before and after.
5) the weekend: Friday's last mid to Sunday's first, and Sunday's first hour.
6) holidays (CME/NYSE): the pre-holiday session hour by hour, the holiday itself where gold still trades (most US
   holidays: Globex is open with an early halt), and the session after, so the daily effects found in GLD
   (calendar_effects.py: pre-holiday +0.17%, post-holiday +0.26% a day) are placed in clock time.
7) year by year: the Asia hours (18:00->03:00) against the rest of the session.
8) the night as a trade after the spread: in at 18, 19, 20 or 21:00, out at 01, 02, 03, 04, 06 or 08:00.
9) the spread in % of the price at each clock hour, 2025-2026 (what the account pays now).
    python3 -I intraday_exness.py [output.json]      (default results/intraday_exness.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402
from common import OUT, exness_minutes, r3, summary  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "intraday_exness.json")
m = exness_minutes()
ny = pd.DatetimeIndex(m.ny)
T = ny.values
BO, AO, BC, AC = m.bo.values, m.ao.values, m.bc.values, m.ac.values
SPLIT = pd.Timestamp("2021-01-01")


def at(t, stale=5):
    """Index of the first minute bar at or after t (within stale minutes), else -1."""
    j = int(np.searchsorted(T, np.datetime64(t)))
    return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else -1


def last_before(t, stale=10):
    """Index of the last minute bar starting before t (within stale minutes), else -1."""
    j = int(np.searchsorted(T, np.datetime64(t))) - 1
    return j if j >= 0 and T[j] >= np.datetime64(t - pd.Timedelta(minutes=stale)) else -1


def mid_o(j):
    return (BO[j] + AO[j]) / 2


def mid_c(j):
    return (BC[j] + AC[j]) / 2


# sessions: name = the New York date of the 16:59 close; hours in session order
sess_dates = pd.DatetimeIndex(sorted(set((ny + pd.Timedelta(hours=6)).normalize())))
sess_dates = sess_dates[sess_dates.dayofweek < 5]
HOURS = list(range(18, 24)) + list(range(0, 17))          # 18..23, 0..16, then the close at 16:59


def clock(d, h, minute=0):
    """New York time of hour h in the session ending on day d (hours 18-23 belong to the evening before)."""
    base = d - pd.Timedelta(days=1) if h >= 18 else d
    return base + pd.Timedelta(hours=h, minutes=minute)


rows = []
for d in sess_dates:
    row = {"session": d}
    for h in HOURS:
        j = at(clock(d, h))
        row[f"b{h}"], row[f"a{h}"] = (BO[j], AO[j]) if j >= 0 else (np.nan, np.nan)
    j = last_before(d + pd.Timedelta(hours=17))
    row["b17"], row["a17"] = (BC[j], AC[j]) if j >= 0 else (np.nan, np.nan)
    rows.append(row)
P = pd.DataFrame(rows).set_index("session")
POINTS = HOURS + [17]
MID = pd.DataFrame({h: (P[f"b{h}"] + P[f"a{h}"]) / 2 for h in POINTS})
BID = pd.DataFrame({h: P[f"b{h}"] for h in POINTS})
ASK = pd.DataFrame({h: P[f"a{h}"] for h in POINTS})
first, second = MID.index < SPLIT, MID.index >= SPLIT


def halves(x):
    x = pd.Series(x)
    return dict(all=summary(x), y2015_2020=summary(x[x.index < SPLIT]), y2021_2026=summary(x[x.index >= SPLIT]))


res = {"data": f"Exness XAUUSDc minutes {m.ts.iloc[0]} .. {m.ts.iloc[-1]} UTC", "sessions": int(len(MID))}

# 1) hour of day
res["1_hour_of_day_mid"] = {f"{a:02d}:00-{b if b != 17 else '16:59'}": halves(np.log(MID[b] / MID[a]))
                            for a, b in zip(POINTS[:-1], POINTS[1:])}

# 2) sessions
SESS = {"asia_18_to_03": (18, 3), "london_03_to_08": (3, 8), "new_york_morning_08_to_12": (8, 12),
        "new_york_afternoon_12_to_1659": (12, 17), "whole_session_18_to_1659": (18, 17)}
res["2_sessions"] = {k: dict(mid=halves(np.log(MID[b] / MID[a])), trade_after_spread=halves(np.log(BID[b] / ASK[a])))
                     for k, (a, b) in SESS.items()}

# 3) all hour pairs
grid = {}
for i, a in enumerate(POINTS[:-1]):
    for b in POINTS[i + 1:]:
        x = np.log(BID[b] / ASK[a])
        s1, s2 = summary(x[first]), summary(x[second])
        grid[f"{a:02d}->{b:02d}"] = dict(t1=s1.get("t"), m1=s1.get("mean_pct"), t2=s2.get("t"), m2=s2.get("mean_pct"), n2=s2.get("n"))
best = sorted(grid, key=lambda k: -(grid[k]["t1"] or -99))[:10]
worst = sorted(grid, key=lambda k: (grid[k]["t1"] or 99))[:10]
both_pos = [k for k, v in grid.items() if (v["m1"] or -1) > 0 and (v["m2"] or -1) > 0]
res["3_hour_pairs_after_spread"] = dict(pairs=len(grid), best10_by_first_half_t={k: grid[k] for k in best},
                                        worst10_by_first_half_t={k: grid[k] for k in worst},
                                        positive_in_both_halves=len(both_pos),
                                        positive_in_both_halves_with_t_over_2_in_each=[k for k in both_pos if (grid[k]["t1"] or 0) > 2 and (grid[k]["t2"] or 0) > 2])

# 4) London fixes (London clock)
ldn = pd.DatetimeIndex(m.ldn).values
LDAYS = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(m.ldn).normalize())))
LDAYS = LDAYS[LDAYS.dayofweek < 5]


def at_ldn(t, stale=5):
    j = int(np.searchsorted(ldn, np.datetime64(t)))
    return j if j < len(ldn) and ldn[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else -1


fix = {}
for nm, hh, mm_ in (("am_fix_10_30", 10, 30), ("pm_fix_15_00", 15, 0)):
    for lab, a_off, b_off in (("60_min_before", -60, 0), ("30_min_before", -30, 0), ("30_min_after", 0, 30), ("60_min_after", 0, 60)):
        vals = {}
        for d in LDAYS:
            t0 = d + pd.Timedelta(hours=hh, minutes=mm_)
            ja, jb = at_ldn(t0 + pd.Timedelta(minutes=a_off)), at_ldn(t0 + pd.Timedelta(minutes=b_off))
            if ja >= 0 and jb >= 0:
                vals[d] = np.log(mid_o(jb) / mid_o(ja))
        fix[f"{nm}_{lab}"] = halves(pd.Series(vals))
res["4_london_fixes_mid"] = fix

# 5) weekend
wk = {}
fri = [d for d in sess_dates if d.dayofweek == 4]
for d in fri:
    jf = last_before(d + pd.Timedelta(hours=17), stale=60)
    js = at(d + pd.Timedelta(days=2, hours=18), stale=30)
    jh = at(d + pd.Timedelta(days=2, hours=19), stale=10)
    if jf >= 0 and js >= 0:
        wk[d] = (np.log(mid_o(js) / mid_c(jf)), np.log(mid_o(jh) / mid_o(js)) if jh >= 0 else np.nan,
                 (AO[js] - BO[js]) / mid_o(js))
W = pd.DataFrame(wk, index=["gap", "first_hour", "spread_at_open"]).T
res["5_weekend"] = dict(friday_close_to_sunday_open_mid=halves(W.gap), sunday_first_hour_mid=halves(W.first_hour),
                        spread_at_sunday_open_median_pct=r3(W.spread_at_open.median() * 100))

# 6) holidays
hol = nymex_holidays("2015-08-01", "2026-12-31")
H = {}
for h, name in hol.items():
    prev = sess_dates[sess_dates < h]
    nxt = sess_dates[sess_dates > h]
    if not len(prev) or not len(nxt) or (h - prev[-1]).days > 4 or (nxt[0] - h).days > 4:
        continue
    p, q = prev[-1], nxt[0]
    e = {"holiday": name}
    if p in MID.index:
        e["pre_session_mid"] = np.log(MID.loc[p, 17] / MID.loc[p, 18])
        for a, b in ((18, 3), (3, 8), (8, 12), (12, 17)):
            e[f"pre_{a:02d}_{b:02d}"] = np.log(MID.loc[p, b] / MID.loc[p, a])
    # the holiday itself: from the pre-holiday close (16:59) to the last quote before 18:00 on the holiday (if any)
    jp = last_before(p + pd.Timedelta(hours=17), stale=600)
    jh = last_before(h + pd.Timedelta(hours=17, minutes=59), stale=60 * 20)
    jn = at(q - pd.Timedelta(hours=6), stale=60 * 30)                 # first quote of the session after (from 18:00)
    e["holiday_traded"] = bool(jh >= 0 and T[jh] > np.datetime64(h))
    if jp >= 0 and jn >= 0:
        e["pre_close_to_next_session_open"] = np.log(mid_o(jn) / mid_c(jp))
    if q in MID.index:
        e["post_session_mid"] = np.log(MID.loc[q, 17] / MID.loc[q, 18])
        for a, b in ((18, 3), (3, 8), (8, 12), (12, 17)):
            e[f"post_{a:02d}_{b:02d}"] = np.log(MID.loc[q, b] / MID.loc[q, a])
    H[h] = e
HD = pd.DataFrame(H).T
num = [c for c in HD.columns if c not in ("holiday", "holiday_traded")]
res["6_holidays"] = {c: halves(HD[c].astype(float).dropna()) for c in num}
res["6_holidays"]["holiday_traded_share"] = r3(HD.holiday_traded.astype(float).mean())
res["6_holidays"]["normal_session_mid_for_comparison"] = halves(np.log(MID[17] / MID[18]))
# 7) the night drift year by year, and as a trade from different hours
res["7_by_year_mid"] = {str(y): dict(asia_18_to_03=summary(np.log(x[3] / x[18])), rest_03_to_1659=summary(np.log(x[17] / x[3])),
                                     whole_session=summary(np.log(x[17] / x[18])))
                        for y, x in MID.groupby(MID.index.year)}
res["8_night_trade_variants_after_spread"] = {f"{a:02d}->{b:02d}": halves(np.log(BID[b] / ASK[a]))
                                              for a in (18, 19, 20, 21) for b in (1, 2, 3, 4, 6, 8)}
rec = MID.index >= "2025-01-01"
res["9_spread_pct_of_price_by_hour_2025_2026_median"] = {f"{h:02d}": r3(((ASK[h] - BID[h]) / MID[h])[rec].median() * 100) for h in POINTS}
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "3_hour_pairs_after_spread"}, indent=1, default=str)[:20000])
