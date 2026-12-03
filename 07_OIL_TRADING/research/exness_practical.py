"""What Exness's own USOIL quotes say about trading the plan there, in Cairo time.

Data: Exness USOIL minute bid/ask (exness_ticks.py -> data/exness/days).
1) trading hours: when the quotes stop and start again around the daily break and the weekend (last 12 months)
2) the spread by Cairo hour (last 12 months) and by year: median and 90th percentile, dollars per barrel and % of price
3) the spread at the moments the plan trades: 14:25 New York (holiday trades, the carry check), 12:00 New York, the
   EIA report (Wednesday 10:30), the first minutes after the daily reopen
4) (no contract switch to time: Exness's price slides from one contract to the next every day, with no jump;
   see exness_price_construction.py)
5) the pre-holiday trade on Exness quotes, event by event, in at the ask and out at the bid:
   a) as signal_today.py printed it: in at 14:25 New York the session before the last session before a NYMEX holiday
      (P-1), out at 14:25 on that last session P (13:15 on Dec 24 and Jul 3, early closes);
   b) only the afternoon of P: in at 12:00 New York on P, out as in a). The intraday tests (intraday_hourly.py H5,
      intraday_targeted.py H, both written before these data were seen) put most of the rise there;
   c) the entry time on P from 09:30 to 13:00, every one shown (no picking), out as in a);
   controls: the same windows one week earlier (P-6 -> P-5, or P-5) and on every other trading day;
   d) the move itself before the spread (mid to mid), 09:30 -> 11:00 and 11:00 -> 14:25, against every other day.
   Split 2019-2022 / 2023-2026. 2020-03-15 .. 2020-06-15 (negative prices) is left out, as everywhere.
Spread = ask - bid of the first quote of each minute.
    python3 exness_practical.py [output.json] [data folder]   (default results/exness_practical.json, data/exness)
    python3 exness_practical.py ../results/exness_practical_ukoil.json ../data/exness/ukoil    (Brent, same days)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "exness_practical.json")
SRC = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "exness")   # e.g. data/exness/ukoil
NY, CAI = "America/New_York", "Africa/Cairo"
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
r4 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)

files = sorted(glob.glob(os.path.join(SRC, "days", "*_BID.parquet")))
if not files:
    sys.exit("no Exness minute files: run exness_ticks.py first")
m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True)
m = m.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
utc = pd.DatetimeIndex(m.ts).tz_localize("UTC")
m["ny"] = utc.tz_convert(NY).tz_localize(None)
m["cai"] = utc.tz_convert(CAI).tz_localize(None)
m["mid_o"], m["mid_c"] = (m.bo + m.ao) / 2, (m.bc + m.ac) / 2
m["spr"] = m.ao - m.bo
m["spr_pct"] = m.spr / m.mid_o * 100
END = m.ts.iloc[-1]
last12 = (m.ts > END - pd.Timedelta(days=365)).values
label = open(os.path.join(SRC, "SOURCE")).read().strip().replace("hourly", "minute") if os.path.exists(os.path.join(SRC, "SOURCE")) \
    else "Exness USOIL minute bid/ask (public tick history)"
res = {"data": dict(source=label, first=str(m.ts.iloc[0]), last=str(END),
                    minutes=int(len(m)), last_12_months_from=str((END - pd.Timedelta(days=365)).date()))}
hm = lambda t: t.strftime("%H:%M")


def spread_row(x):
    return dict(n=int(len(x)), median_usd=r4(x.spr.median()), p90_usd=r4(x.spr.quantile(0.9)),
                median_pct=r4(x.spr_pct.median()), p90_pct=r4(x.spr_pct.quantile(0.9)))


# 1) trading hours ----------------------------------------------------------------------------------------------------
L = m[last12].reset_index(drop=True)
gap = L.ts.diff().dt.total_seconds().div(60)
brk = np.flatnonzero(gap.values > 30)
rows = []
for j in brk:
    a, b = L.iloc[j - 1], L.iloc[j]
    kind = "weekend" if b.ny.dayofweek == 6 or (b.ny - a.ny) > pd.Timedelta(days=1.5) else "daily"
    rows.append(dict(kind=kind, stop_ny=hm(a.ny + pd.Timedelta(minutes=1)), start_ny=hm(b.ny), stop_cairo=hm(a.cai + pd.Timedelta(minutes=1)),
                     start_cairo=hm(b.cai), hours=round((b.ts - a.ts).total_seconds() / 3600, 2)))
B = pd.DataFrame(rows)
hours = {}
for kind, g in B.groupby("kind"):
    hours[kind] = dict(n=int(len(g)), usual_stop_new_york=g.stop_ny.mode().iloc[0], usual_start_new_york=g.start_ny.mode().iloc[0],
                       stop_cairo_seen={k: int(v) for k, v in g.stop_cairo.value_counts().head(3).items()},
                       start_cairo_seen={k: int(v) for k, v in g.start_cairo.value_counts().head(3).items()},
                       unusual=g[(g.stop_ny != g.stop_ny.mode().iloc[0]) | (g.start_ny != g.start_ny.mode().iloc[0])].head(12).to_dict("records"))
res["1_trading_hours_last_12m"] = hours

# 2) spread by Cairo hour ---------------------------------------------------------------------------------------------
res["2_spread_by_cairo_hour_last_12m"] = {f"{k:02d}": spread_row(g) for k, g in L.groupby(L.cai.dt.hour)}
res["2_spread_by_year"] = {str(k): spread_row(g) for k, g in m.groupby(m.ts.dt.year)}

# 3) the spread at the plan's moments ---------------------------------------------------------------------------------
nyhm = m.ny.dt.hour * 60 + m.ny.dt.minute
wd = m.ny.dt.dayofweek
first_after_break = np.r_[True, m.ts.diff().dt.total_seconds().values[1:] > 30 * 60]
k_after = pd.Series(first_after_break).cumsum()
mins_since_open = m.groupby(k_after.values).cumcount()
moments = {"14:25 New York (holiday trades, daily carry check)": (nyhm == 14 * 60 + 25) & (wd < 5),
           "12:00 New York (afternoon holiday trade)": (nyhm == 12 * 60) & (wd < 5),
           "10:30 Wednesday (EIA report)": (nyhm == 10 * 60 + 30) & (wd == 2),
           "10:35 Wednesday": (nyhm == 10 * 60 + 35) & (wd == 2),
           "first 5 minutes after any reopen": mins_since_open < 5,
           "15-60 minutes after any reopen": (mins_since_open >= 15) & (mins_since_open < 60),
           "any minute": pd.Series(True, index=m.index)}
res["3_spread_at_moments"] = {k: dict(last_12m=spread_row(m[v.values & last12]), all_years=spread_row(m[v.values]))
                              for k, v in moments.items()}

# 5) the pre-holiday trade on Exness quotes ---------------------------------------------------------------------------
HOL = nymex_holidays("2018-01-01", "2028-12-31").index
td = pd.bdate_range("2018-01-01", "2028-06-30")
td = td[~td.isin(HOL)]
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-16"))
T = m.ny.values
EARLY = {(12, 24), (7, 3)}


def at(t, stale=5):
    """Row of the first quote at or after t (within `stale` minutes), else None."""
    j = int(np.searchsorted(T, np.datetime64(t)))
    return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else None


def trade(t_in, t_out):
    """Log return in at the ask, out at the bid; None if either quote is missing."""
    if t_out <= t_in:
        return None
    a, b = at(t_in), at(t_out)
    if a is None or b is None:
        return None
    return float(np.log(m.bo.iloc[b] / m.ao.iloc[a]))


def summary(x):
    x = np.asarray([v for v in x if v is not None], float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return dict(n=int(len(x)))
    return dict(n=int(len(x)), mean_pct=r3(x.mean() * 100), t=r3(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
                winners=r3((x > 0).mean()), median_pct=r3(np.median(x) * 100), sd_pct=r3(x.std(ddof=1) * 100))


hhmm = lambda d, s_: d + pd.Timedelta(hours=int(s_[:2]), minutes=int(s_[3:]))
out_t = lambda d: hhmm(d, "13:15" if (d.month, d.day) in EARLY else "14:25")
ENTRIES = ["09:30", "10:00", "11:00", "11:30", "12:00", "12:30", "13:00"]
pre = pre_holiday_days(td)
first, last = m.ny.iloc[0] + pd.Timedelta(days=8), m.ny.iloc[-1] - pd.Timedelta(hours=12)
ev = []
for P, name in pre.items():
    if not (first < P < last) or SKIP[0] <= P <= SKIP[1]:
        continue
    k = td.get_loc(P)
    C, Cp = td[k - 5], td[k - 6]                                    # one week earlier
    row = dict(pre_holiday_day=str(P.date()), holiday=name, early_close=(P.month, P.day) in EARLY,
               overnight_signal_trade=trade(hhmm(td[k - 1], "14:25"), out_t(P)),
               control_overnight=trade(hhmm(Cp, "14:25"), hhmm(C, "14:25")))
    for e in ENTRIES:
        row[f"P_from_{e}"] = trade(hhmm(P, e), out_t(P))
        row[f"control_from_{e}"] = trade(hhmm(C, e), hhmm(C, "14:25"))
    ev.append(row)
E = pd.DataFrame(ev)
yr = pd.to_datetime(E.pre_holiday_day)
IS, OOS = yr < "2023-01-01", yr >= "2023-01-01"
others = [d for d in td if first < d < last and d not in pre.index and not (SKIP[0] <= d <= SKIP[1]) and (d.month, d.day) not in EARLY]
O = pd.DataFrame([{e: trade(hhmm(d, e), hhmm(d, "14:25")) for e in ENTRIES} for d in others], index=others)
sec = {}
for col, ctl, label in [("overnight_signal_trade", "control_overnight", "a_overnight_as_signal_today (P-1 14:25 -> P 14:25)")] + \
        [(f"P_from_{e}", f"control_from_{e}", f"{'b_' if e == '12:00' else 'c_'}P_{e}_to_14:25") for e in ENTRIES]:
    x = E[col].astype(float)
    sec[label] = dict(all=summary(x), y2019_2022=summary(x[IS]), y2023_2026=summary(x[OOS]),
                      without_early_closes=summary(x[~E.early_close]), early_closes_only=summary(x[E.early_close]),
                      control_one_week_earlier=summary(E[ctl].astype(float)))
    e = col.replace("P_from_", "")
    if e in O:
        sec[label]["control_every_other_day"] = summary(O[e].astype(float))
sec["by_holiday_P_12:00_to_14:25"] = {h: summary(g["P_from_12:00"].astype(float)) for h, g in E.groupby("holiday")}
sec["by_holiday_overnight"] = {h: summary(g["overnight_signal_trade"].astype(float)) for h, g in E.groupby("holiday")}
both = E[["overnight_signal_trade", "P_from_12:00"]].astype(float).dropna()
sec["afternoon_vs_overnight_same_events"] = dict(n=int(len(both)), corr=r3(both.corr().iloc[0, 1]),
                                                 overnight=summary(both.overnight_signal_trade), afternoon=summary(both["P_from_12:00"]))
mid = (m.bo + m.ao).values / 2                                       # before the spread: is the move itself there?


def mid_move(d, a, b):
    i, j = at(hhmm(d, a)), at(hhmm(d, b))
    return np.nan if i is None or j is None else float(np.log(mid[j] / mid[i]))


normal = [P for P in E.pre_holiday_day.map(pd.Timestamp) if (P.month, P.day) not in EARLY]
for a, b in (("09:30", "11:00"), ("11:00", "14:25")):
    e = np.array([mid_move(P, a, b) for P in normal])
    o = np.array([mid_move(d, a, b) for d in others])
    e, o = e[np.isfinite(e)], o[np.isfinite(o)]
    f = np.array([mid_move(d, a, b) for d in others if d.dayofweek == 4])   # a normal weekend ahead: a smaller version?
    w = np.array([mid_move(d, a, b) for d in others if d.dayofweek < 4])
    f, w = f[np.isfinite(f)], w[np.isfinite(w)]
    sec[f"mid_move_{a}_to_{b}_without_early_closes"] = dict(
        pre_holiday=summary(e), other_days=summary(o),
        difference_t=r3((e.mean() - o.mean()) / np.sqrt(e.var(ddof=1) / len(e) + o.var(ddof=1) / len(o))) if len(e) > 2 else None,
        control_fridays_not_pre_holiday=summary(f), control_monday_to_thursday=summary(w),
        fridays_minus_mon_thu_t=r3((f.mean() - w.mean()) / np.sqrt(f.var(ddof=1) / len(f) + w.var(ddof=1) / len(w))) if len(f) > 2 else None)
# where does the rise stop? Entry fixed at 11:00, every exit (normal days). Chosen beforehand: 14:25, just before the
# 14:30 settlement; the later ones only check that nothing is left after it.
sec["exit_grid_from_11:00_without_early_closes"] = {x: summary([trade(hhmm(P, "11:00"), hhmm(P, x)) for P in normal])
                                                    for x in ("12:00", "13:00", "13:30", "14:00", "14:25", "14:35", "15:00", "16:00")}
# how exact must the entry be? Every 5 minutes 10:00 .. 12:00 to the usual exit (all events, early closes included)
Ps = list(E.pre_holiday_day.map(pd.Timestamp))
sec["entry_every_5_minutes_to_usual_exit"] = {f"{k // 60:02d}:{k % 60:02d}": summary([trade(P + pd.Timedelta(minutes=k), out_t(P)) for P in Ps])
                                              for k in range(600, 721, 5)}
sec["events"] = E.round(5).to_dict("records")
res["5_holiday_trade_on_exness"] = sec

os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
show = {k: v for k, v in res.items() if k not in ("2_spread_by_cairo_hour_last_12m",)}
if "5_holiday_trade_on_exness" in show:
    show["5_holiday_trade_on_exness"] = {a: b for a, b in show["5_holiday_trade_on_exness"].items() if a != "events"}
print(json.dumps(show, indent=1, default=str))
print("spread by Cairo hour, last 12 months (median usd / %):",
      {k: (v["median_usd"], v["median_pct"]) for k, v in res["2_spread_by_cairo_hour_last_12m"].items()})
