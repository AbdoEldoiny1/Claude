"""Is the pre-holiday rise in oil real? Independent checks of the PRE_HOLIDAY candidate from calendar_micro.py.

1) A real exchange-holiday calendar (fixed in advance), not gaps in the data.
2) Six price series: rolled front WTI futures (EIA, 1986-2024), the tradable splice (EIA rolled -> USO),
   USO and BNO (ETFs that roll futures, like a CFD), WTI spot and Brent spot (EIA, no roll at all).
3) Breakdown by holiday, by decade, by curve state (backwardation / contango); median, win rate, sign test.
4) Placebo: the same number of random trading days in each year, 20,000 times -> p-value.
5) Where in the day does it happen? USO open/close splits the pre-holiday day into overnight and daytime.
6) Mechanism: Brent before US holidays when ICE stays OPEN vs when both exchanges close.

Trade studied: long from the close of the day before the pre-holiday session to the close of the pre-holiday session.
"""
import json
import os
import warnings
from math import comb

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
COST = 0.00084                       # spread 0.07% + one night swap 0.014%
rng = np.random.default_rng(23)


HOL = nymex_holidays()
ICE_CLOSED_TOO = {"Good Friday", "Christmas", "NewYear"}       # Brent (ICE Europe) is shut on these as well
SKIP = ("2020-03-15", "2020-06-15")                           # negative-price period, USO restructuring


def load():
    ns = {"__file__": os.path.join(os.path.dirname(__file__), "fundamentals.py")}
    src = open(ns["__file__"], encoding="utf-8").read().split("# weekly entries")[0]
    exec(compile(src, ns["__file__"], "exec"), ns)
    raw = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), index_col=0, parse_dates=True).sort_index()
    etf = lambda f: pd.read_csv(os.path.join(DATA, f), parse_dates=["Date"]).set_index("Date").sort_index()
    uso, bno = etf("USO_1d.csv"), etf("BNO_1d.csv")
    us_hol = set(HOL.index)
    drop_hol = lambda s: s[~s.index.isin(us_hol)]
    ser = {
        "WTI_futures_rolled_EIA": drop_hol(ns["r1"][ns["r1"].index <= ns["end_eia"]]),
        "WTI_tradable_splice": drop_hol(ns["rf"]),
        "USO_etf": uso.Close.pct_change(),
        "WTI_spot_EIA": drop_hol(raw.RWTC.dropna()).pct_change(),
        "BRENT_spot_EIA": raw.RBRTE.dropna().pct_change(),
        "BNO_etf": bno.Close.pct_change(),
    }
    for k in ser:
        s = ser[k].replace([np.inf, -np.inf], np.nan).dropna()
        ser[k] = s[(s.index < SKIP[0]) | (s.index > SKIP[1])]
    carry = (raw.RCLC1 > raw.RCLC2).where(raw.RCLC1.notna() & raw.RCLC2.notna())
    return ser, uso, raw, carry


def pre_holiday_days(idx, raw_idx=None):
    """Last trading day strictly before each exchange holiday (within 4 calendar days)."""
    rows = []
    for h, name in HOL.items():
        if h <= idx[0] or h > idx[-1]:
            continue
        j = idx.searchsorted(h) - 1
        if j < 1 or (h - idx[j]).days > 4:
            continue
        traded_on_holiday = raw_idx is not None and h in raw_idx
        rows.append((idx[j], name, h, traded_on_holiday))
    return pd.DataFrame(rows, columns=["day", "holiday", "date", "open_on_holiday"]).drop_duplicates("day").set_index("day")


def describe(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return dict(n=n)
    wins = int((x > 0).sum())
    p_sign = sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n
    return dict(n=n, mean_pct=round(float(x.mean() * 100), 3), median_pct=round(float(np.median(x) * 100), 3),
                win=round(wins / n, 3), t=round(float(x.mean() / x.std(ddof=1) * np.sqrt(n)), 2),
                sign_p=round(p_sign, 4), net_mean_pct=round(float((x - COST).mean() * 100), 3))


def placebo_p(r, days, draws=20000):
    years = pd.Index(days.year)
    counts = years.value_counts()
    pools = {y: r[r.index.year == y].values for y in counts.index}
    real = r.reindex(days).mean()
    sims = np.array([np.mean(np.concatenate([rng.choice(pools[y], c, replace=False) for y, c in counts.items()]))
                     for _ in range(draws)])
    return round(float((sims >= real).mean()), 4)


ser, uso, raw, carry = load()
res, events = {}, []
PERIODS = {"1986-1995": ("1986", "1996"), "1996-2005": ("1996", "2006"), "2006-2015": ("2006", "2016"),
           "2016-2026": ("2016", "2027")}
for name, r in ser.items():
    ph = pre_holiday_days(r.index, raw.RBRTE.dropna().index if name == "BRENT_spot_EIA" else None)
    ph["ret"] = r.reindex(ph.index).values
    pos = r.index.get_indexer(ph.index)
    ph["ret_day_before"] = [r.iloc[i - 1] if i >= 1 else np.nan for i in pos]
    ph["ret_after"] = [r.iloc[i + 1] if i + 1 < len(r) else np.nan for i in pos]
    ph = ph.dropna(subset=["ret"])
    out = dict(period=f"{r.index[0].date()}..{r.index[-1].date()}",
               all_days=describe(r.values), pre_holiday=describe(ph.ret), placebo_p=placebo_p(r, ph.index),
               day_before_pre_holiday=describe(ph.ret_day_before.dropna()),
               first_day_after_holiday=describe(ph.ret_after.dropna()),
               by_period={p: describe(ph.ret[(ph.index >= a) & (ph.index < b)]) for p, (a, b) in PERIODS.items()
                          if ((ph.index >= a) & (ph.index < b)).sum() >= 8},
               by_holiday={h: describe(g.ret) for h, g in ph.groupby("holiday")})
    if name.startswith("WTI_futures"):
        cs = carry.shift(1).reindex(ph.index)
        out["by_curve_state"] = {"backwardation": describe(ph.ret[cs == 1]), "contango": describe(ph.ret[cs == 0])}
    if name == "BRENT_spot_EIA":
        out["brent_ICE_open_on_US_holiday"] = describe(ph.ret[ph.open_on_holiday])
        out["brent_ICE_closed_too"] = describe(ph.ret[~ph.open_on_holiday])
    res[name] = out
    for d, row in ph.iterrows():
        events.append(dict(series=name, day=d.date(), holiday=row.holiday, ret_pct=round(row.ret * 100, 3)))

# where in the day: USO overnight (close t-1 -> open t) and daytime (open t -> close t)
u = uso[(uso.index < SKIP[0]) | (uso.index > SKIP[1])]
on = (u.Open / u.Close.shift(1) - 1).dropna()
dy = (u.Close / u.Open - 1).dropna()
ph = pre_holiday_days(u.index)
res["USO_intraday_split"] = {"overnight_pre_holiday": describe(on.reindex(ph.index).dropna()),
                             "daytime_pre_holiday": describe(dy.reindex(ph.index).dropna()),
                             "overnight_all_days": describe(on), "daytime_all_days": describe(dy)}

pd.DataFrame(events).to_csv(os.path.join(OUT, "holiday_events.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "holiday_effect.json"), "w"), indent=1, default=str)

f = lambda v: (f"n={v['n']:4d} mean={v['mean_pct']:+.3f}% med={v['median_pct']:+.3f}% win={v['win']:.2f} "
               f"t={v['t']:+.2f} net={v['net_mean_pct']:+.3f}%") if v.get("n", 0) >= 3 else f"n={v.get('n')}"
for name, v in res.items():
    if name == "USO_intraday_split":
        continue
    print(f"\n=== {name}  {v['period']}")
    print(f"  all days        {f(v['all_days'])}")
    print(f"  PRE-HOLIDAY     {f(v['pre_holiday'])}  placebo p={v['placebo_p']}")
    print(f"  day before it   {f(v['day_before_pre_holiday'])}")
    print(f"  after holiday   {f(v['first_day_after_holiday'])}")
    for p, x in v["by_period"].items():
        print(f"    {p}   {f(x)}")
    for h, x in v["by_holiday"].items():
        print(f"    {h:26s} {f(x)}")
    for k in ("by_curve_state",):
        if k in v:
            for s, x in v[k].items():
                print(f"    curve {s:13s} {f(x)}")
    if "brent_ICE_open_on_US_holiday" in v:
        print(f"    Brent, ICE open on the US holiday: {f(v['brent_ICE_open_on_US_holiday'])}")
        print(f"    Brent, ICE closed too:             {f(v['brent_ICE_closed_too'])}")
print("\n=== USO: where in the pre-holiday day does the move happen?")
for k, x in res["USO_intraday_split"].items():
    print(f"  {k:24s} {f(x)}")
