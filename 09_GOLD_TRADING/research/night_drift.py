"""Is gold's rise really in the Asian hours, and can the cent account take it?

intraday_exness.py (Exness XAUUSDc, 2015-08 .. 2026-11): of gold's +0.038% a session, +0.027% came between 18:00 and
03:00 New York, in both halves. Before anything is built on that:
1) the reopen: the 18:00 price is the first after the daily 17:00-18:00 break. If the first quotes sit low (a quote
   effect, not a move), the break gap (16:59 -> 18:00) is negative and the first hour mirrors it. So: the break gap,
   the first hours, and the spread in % of the price at 18:00, 19:00, 20:00.
2) every 9-hour window of the session (mid): where 18->03 and 19->04 stand among all windows of that length.
3) year by year, gold's falling years apart, and by the weekday the session ends (Monday = the Sunday-evening start).
4) the trade after the spread (in at the ask, out at the bid; nothing is held over the 17:00 roll, so no swap) at
   18, 19 or 20:00 -> 02, 03 or 04:00: by half and by year, compounded at 1x, against holding gold all the time
   (every session, the break and the weekends, minus a swap of 0, 3% or 6% a year when the account is not swap-free).
5) with the trend rule of strategies_daily.py (6-month GLD return above 0, known at the GLD close before the session
   starts): nights only while the trend is up.
    python3 -I night_drift.py [output.json]      (default results/night_drift.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, gld, r3, summary  # noqa: E402
from sessions import labels, matrices  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "night_drift.json")
SPLIT = pd.Timestamp("2021-01-01")
MID, BID, ASK = matrices(60)
S = MID.index
res = {"sessions": int(len(S)), "first": str(S[0].date()), "last": str(S[-1].date())}


def halves(x):
    x = pd.Series(x).astype(float)
    return dict(all=summary(x), y2015_2020=summary(x[x.index < SPLIT]), y2021_2026=summary(x[x.index >= SPLIT]))


# 1) the reopen ---------------------------------------------------------------------------------------------------
prev_close = MID["17"].shift(1)
consecutive = pd.Series(S, index=S).diff().dt.days == 1
brk = np.log(MID["18:00"] / prev_close).where(consecutive)
spr = lambda lab: ((ASK[lab] - BID[lab]) / MID[lab])            # noqa: E731
rec = S >= "2025-01-01"
res["1_reopen"] = dict(
    break_gap_1659_to_1800=halves(brk), hour_18_to_19=halves(np.log(MID["19:00"] / MID["18:00"])),
    hour_19_to_20=halves(np.log(MID["20:00"] / MID["19:00"])), hour_20_to_21=halves(np.log(MID["21:00"] / MID["20:00"])),
    break_plus_first_hour=halves(np.log(MID["19:00"] / prev_close).where(consecutive)),
    spread_pct_median_2025_2026={lab: r3(spr(lab)[rec].median() * 100) for lab in ("17", "18:00", "19:00", "20:00", "02:00", "03:00", "04:00")},
    spread_pct_median_2015_2020={lab: r3(spr(lab)[S < SPLIT].median() * 100) for lab in ("17", "18:00", "19:00", "20:00", "03:00")})

# 2) all 9-hour windows ---------------------------------------------------------------------------------------------
L = labels(60)
win = {}
for i, a in enumerate(L):
    if i + 9 < len(L):
        b = L[i + 9]
        x = np.log(MID[b] / MID[a])
        h = halves(x)
        win[f"{a}->{b}"] = dict(t_all=h["all"].get("t"), mean_all=h["all"].get("mean_pct"),
                                t_2015_2020=h["y2015_2020"].get("t"), t_2021_2026=h["y2021_2026"].get("t"))
res["2_nine_hour_windows_mid"] = win

# 3) by year / weekday ---------------------------------------------------------------------------------------------
asia = np.log(MID["03:00"] / MID["18:00"])
asia19 = np.log(MID["03:00"] / MID["19:00"])
rest = np.log(MID["17"] / MID["03:00"])
whole = np.log(MID["17"] / MID["18:00"])
yr = {}
for y in sorted(set(S.year)):
    s = S.year == y
    yr[str(y)] = dict(asia_18_to_03=summary(asia[s]), asia_19_to_03=summary(asia19[s]), rest_03_to_17=summary(rest[s]),
                      whole_session=summary(whole[s]), break_gaps_sum_pct=r3(brk[s].sum() * 100),
                      asia_sum_pct=r3(asia[s].sum() * 100), rest_sum_pct=r3(rest[s].sum() * 100))
res["3_by_year_mid"] = yr
res["3_by_weekday_session_ends_mid"] = {nm: dict(asia_18_to_03=halves(asia[S.dayofweek == k]), rest_03_to_17=halves(rest[S.dayofweek == k]))
                                        for k, nm in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday"])}

# 4) the trade ------------------------------------------------------------------------------------------------------
g = gld().Close
g_full = np.log(g).diff()
trades = {}
for a in ("18:00", "19:00", "20:00"):
    for b in ("02:00", "03:00", "04:00"):
        x = np.log(BID[b] / ASK[a])
        by_year = {str(y): r3((np.exp(x[S.year == y].sum()) - 1) * 100) for y in sorted(set(S.year))}
        trades[f"{a}->{b}"] = dict(**halves(x), compounded_1x_by_year_pct=by_year)
res["4_night_trades_after_spread"] = trades
hold = {}
for y in sorted(set(g_full.index.year)):
    if y < 2015:
        continue
    x = g_full[g_full.index.year == y]
    if y == 2015:
        x = x[x.index >= S[0]]
    days = (x.index[-1] - x.index[0]).days + 1                    # calendar days held (a swap is charged every night)
    hold[str(y)] = {f"swap_{k}pct": r3((np.exp(x.sum() - k / 100 * days / 365) - 1) * 100) for k in (0, 3, 6)}
res["4_hold_gold_all_the_time_by_year_pct"] = hold

# 5) with the trend rule -----------------------------------------------------------------------------------------------
trend = (g / g.shift(126) - 1 > 0)
# the session ending on day d starts at 18:00 on the trading day before: the last GLD close before it is that day's
t_known = trend.reindex(S, method="ffill").shift(1)
x = np.log(BID["03:00"] / ASK["19:00"])
res["5_trend_filter_19_to_03_after_spread"] = dict(
    trend_up=halves(x[t_known == True]), trend_down=halves(x[t_known == False]),   # noqa: E712
    share_of_sessions_trend_up=r3(t_known.mean()))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:3000])
