"""Before a normal weekend: a smaller version of the pre-holiday rise, and is it the shorts again?

If the pre-holiday rise is speculators buying back shorts so as not to be stuck while NYMEX is shut
(holiday_positioning.py), a normal weekend, a shorter closure, should show a smaller rise on Friday, and mostly when
speculators hold more shorts than usual. Everything below is fixed from holiday_positioning.py before looking:
the series (WTI tradable splice 1986-2026), the reading (non-commercial shorts / open interest against its own last
3 years, z-score, a report counted from the Saturday after it, known before the trade) and the cut-off (z above 0).
  1) daily: Friday's session (Thursday settlement -> Friday settlement) on Fridays that are not pre-holiday days,
     split by z > 0 / z <= 0; Monday-Thursday sessions split the same way as the control; 1986-2005 and 2006-2026.
  2) Exness minute bars (USOIL, 2019-2026): Friday 11:00 -> 14:25 New York, the mid move and the trade after the
     spread (in at the ask, out at the bid), split the same way; Monday-Thursday as the control.
Difference of means with a label-shuffle p-value (two-sided, 20,000 shuffles).
    python3 weekend_positioning.py [output.json]     (default results/weekend_positioning.json)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402
src = os.path.join(HERE, "holiday_effect.py")
ns = {"__file__": src}
exec(compile(open(src, encoding="utf-8").read().split("ser, uso, raw, carry = load()")[0], src, "exec"), ns)
ser, uso, raw, carry = ns["load"]()
pre_holiday_days, DATA = ns["pre_holiday_days"], ns["DATA"]
ROOT = os.path.dirname(HERE)
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "weekend_positioning.json")
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-16"))
rng = np.random.default_rng(7)
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)


def z3y(s, weeks=156, min_weeks=52):
    return (s - s.rolling(weeks, min_periods=min_weeks).mean()) / s.rolling(weeks, min_periods=min_weeks).std()


def known_at(weekly, days):
    """Latest weekly value whose report was out before each day (report Tuesday, used from the Saturday after)."""
    w = weekly.dropna()
    w.index = w.index + pd.Timedelta(days=4)
    v = w.reindex(w.index.union(days)).ffill().reindex(days)
    age = pd.Series(days, index=days) - pd.Series(w.index, index=w.index).reindex(w.index.union(days)).ffill().reindex(days)
    return v.where(age <= pd.Timedelta(days=21)).values


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return dict(n=int(len(x)))
    return dict(n=int(len(x)), mean_pct=r3(x.mean() * 100), t=r3(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
                winners=r3((x > 0).mean()))


def split(ret, z):
    """ret where z > 0 against ret where z <= 0, with a shuffle p-value."""
    d = pd.DataFrame({"ret": ret, "z": z}).dropna()
    a, b = d.ret[d.z > 0].values, d.ret[d.z <= 0].values
    out = dict(more_shorts_than_usual=summary(a), fewer_shorts_than_usual=summary(b))
    if len(a) < 5 or len(b) < 5:
        return out
    diff, allv, k = a.mean() - b.mean(), d.ret.values, len(a)
    sims = np.empty(20000)
    for i in range(len(sims)):
        p = rng.permutation(len(allv))
        sims[i] = allv[p[:k]].mean() - allv[p[k:]].mean()
    out.update(diff_pct=r3(diff * 100), p_two_sided=r3((np.abs(sims) >= abs(diff)).mean()))
    return out


leg = pd.read_csv(os.path.join(DATA, "cot_legacy_wti.csv"), parse_dates=["report_date"]).set_index("report_date").sort_index()
share = leg.nc_short / leg.oi

# 1) daily ----------------------------------------------------------------------------------------------------------------
r = ser["WTI_tradable_splice"].dropna()
ph = set(pre_holiday_days(r.index).index)
z = pd.Series(known_at(z3y(share), r.index), index=r.index).shift(1)    # known at the previous session's settlement
normal = ~r.index.isin(list(ph))
fri, mon_thu = normal & (r.index.dayofweek == 4), normal & (r.index.dayofweek < 4)
res = {"series": "WTI tradable splice (EIA rolled front to 2024-04, USO after)",
       "cot_last_report": str(leg.index[-1].date()),
       "how_to_read": "diff_pct > 0: Friday rises more when speculators hold more shorts than usual (what short "
                      "covering before the weekend says); the same split on Monday-Thursday should show no such gap"}
daily = {}
for part, sl in (("all", slice(None)), ("y1986_2005", slice(None, "2005")), ("y2006_2026", slice("2006", None))):
    rr, zz = r.loc[sl], z.loc[sl]
    f, w = fri[r.index.slice_indexer(sl.start, sl.stop)], mon_thu[r.index.slice_indexer(sl.start, sl.stop)]
    daily[part] = dict(fridays_all=summary(rr[f]), monday_to_thursday_all=summary(rr[w]),
                       fridays_split=split(rr[f], zz[f]), monday_to_thursday_split=split(rr[w], zz[w]))
res["1_daily_settlement_to_settlement"] = daily

# 2) Exness intraday --------------------------------------------------------------------------------------------------------
files = sorted(glob.glob(os.path.join(DATA, "exness", "days", "*_BID.parquet")))
if files:
    m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True)
    m = m.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    T = pd.DatetimeIndex(m.ts).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None).values

    def at(t, stale=5):
        j = int(np.searchsorted(T, np.datetime64(t)))
        return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else None

    def moves(d):
        a, b = at(d + pd.Timedelta(hours=11)), at(d + pd.Timedelta(hours=14, minutes=25))
        if a is None or b is None:
            return np.nan, np.nan
        mid = np.log((m.bo.iloc[b] + m.ao.iloc[b]) / (m.bo.iloc[a] + m.ao.iloc[a]))
        return mid, np.log(m.bo.iloc[b] / m.ao.iloc[a])

    hol = nymex_holidays("2018-01-01", "2027-12-31").index
    td = pd.bdate_range(pd.Timestamp(T[0]).normalize() + pd.Timedelta(days=1), pd.Timestamp(T[-1]).normalize() - pd.Timedelta(days=1))
    td = td[~td.isin(hol)]
    pre = set(pre_holiday_days(td).index)
    days = [d for d in td if d not in pre and not (SKIP[0] <= d <= SKIP[1])]
    # a report is used from the Saturday after it, so the reading on a day is known before its 11:00 entry
    zx = pd.Series(known_at(z3y(share), pd.DatetimeIndex(days)), index=days)
    X = pd.DataFrame([moves(d) for d in days], index=days, columns=["mid", "trade"])
    X["z"] = zx
    intr = {}
    for name, sel in (("fridays", X.index.dayofweek == 4), ("monday_to_thursday", X.index.dayofweek < 4)):
        g = X[sel]
        intr[name] = dict(mid_all=summary(g.mid), trade_after_spread_all=summary(g.trade),
                          mid_split=split(g.mid, g.z), trade_after_spread_split=split(g.trade, g.z),
                          trade_y2019_2022_split=split(g.trade[g.index < "2023-01-01"], g.z[g.index < "2023-01-01"]),
                          trade_y2023_2026_split=split(g.trade[g.index >= "2023-01-01"], g.z[g.index >= "2023-01-01"]))
    dd = {k: r3(intr["fridays"][k].get("diff_pct", np.nan) - intr["monday_to_thursday"][k].get("diff_pct", np.nan))
          for k in ("mid_split", "trade_after_spread_split")}
    intr["friday_gap_minus_monday_to_thursday_gap_pct"] = dd
    res["2_exness_friday_11_00_to_14_25"] = intr

res["reading"] = (
    "No weekend version of the holiday short covering. Daily, 1986-2026: Fridays are a little up (+0.11%, fading to "
    "+0.05% since 2006), and not more when speculators hold more shorts: about equal in 1986-2005, lower in 2006-2026. "
    "On Exness 2019-2026 the Friday afternoon is higher with more shorts, but Monday-Thursday afternoons split the same "
    "way by about as much, so nothing is Friday's own. That general split (afternoons weak when speculators hold fewer "
    "shorts than usual) shows in both halves of 2019-2026, but the daily data turn it around between 1986-2005 and "
    "2006-2026, and a 3-year reading changes slowly (the days come in long runs, so they are far fewer independent "
    "cases than they look): not a trade.")
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
