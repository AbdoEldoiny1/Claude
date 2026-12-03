"""Out-of-sample check of the short-covering explanation on two other NYMEX energy markets.

holiday_positioning.py found that in WTI the pre-holiday rise mostly disappears when speculators hold unusually few
shorts. If that is the mechanism (shorts bought back before the exchange closes), the same split must work in other
markets, each with its OWN speculator positions, using exactly the same rule (nothing re-fitted):
  - NY Harbor gasoline spot (EIA, 1986-2026) with CFTC non-commercial positions in NYMEX gasoline
    (unleaded gasoline to 2006, RBOB after);
  - NY Harbor heating oil spot (EIA, 1986-2026) with CFTC positions in NYMEX heating oil / ULSD;
  - natural gas front future (Yahoo NG=F, 2000-2026; the day the series switches contract, the session after the
    last trading day, is left out) with CFTC positions in NYMEX natural gas.
  (Henry Hub gas spot is not used: its pre-holiday price covers delivery over the whole holiday, a different thing.)
Rule as in WTI: speculator shorts / open interest, z-score against the last 3 years (past data only), report used
from the Saturday after its Tuesday date; split at z = 0 and in thirds. Same-year random days as context.
    python3 holiday_positioning_energy.py [output.json]     (default results/holiday_positioning_energy.json)
Needs data/cot_legacy_energy.csv (CFTC legacy futures-only report, publicreporting.cftc.gov dataset 6dca-aqww,
codes 111652 unleaded gasoline, 111659 RBOB, 022651 heating oil / ULSD, 023651 natural gas) and data/NGF_1d.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "holiday_positioning_energy.json")
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-15"))
HOL = nymex_holidays().index
rng = np.random.default_rng(8)


def eia(name):
    x = pd.read_excel(os.path.join(DATA, "eia", name), sheet_name="Data 1", skiprows=2)
    s = pd.Series(x.iloc[:, 1].values, index=pd.to_datetime(x.iloc[:, 0])).dropna().sort_index()
    s = s[(s > 0) & ~s.index.isin(HOL)]
    r = s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    return r[(r.index < SKIP[0]) | (r.index > SKIP[1])]


def z3y(s, weeks=156, min_weeks=52):
    return (s - s.rolling(weeks, min_periods=min_weeks).mean()) / s.rolling(weeks, min_periods=min_weeks).std()


def known_at(weekly, days):
    w = weekly.dropna()
    w.index = w.index + pd.Timedelta(days=4)                          # Tuesday report, out Friday, used from Saturday
    u = w.index.union(days)
    v = w.reindex(u).ffill().reindex(days)
    last = pd.Series(w.index, index=w.index).reindex(u).ffill().reindex(days)
    return v.where((pd.Series(days, index=days) - last) <= pd.Timedelta(days=21)).values


cot = pd.read_csv(os.path.join(DATA, "cot_legacy_energy.csv"), dtype={"code": str}, parse_dates=["report_date"])
share = {c: g.set_index("report_date").sort_index().eval("nc_short / oi") for c, g in cot.groupby("code")}
zc = {c: z3y(s) for c, s in share.items()}
gas_z = pd.concat([zc["111652"].loc[:"2006-12-05"], zc["111659"].loc["2006-12-06":]]).dropna()   # unleaded, then RBOB
MARKETS = {"gasoline_NYH": ("EER_EPMRU_PF4_Y35NY_DPGd.xls", gas_z), "heating_oil_NYH": ("EER_EPD2F_PF4_Y35NY_DPGd.xls",
                                                                                         zc["022651"].dropna()),
           "natural_gas_future": ("NGF_1d.csv", zc["023651"].dropna())}


def ng_future():
    """Yahoo NG=F settle-to-settle returns without the contract-switch day (checked: +1.5% average jump that day)."""
    d = pd.read_csv(os.path.join(DATA, "NGF_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
    d = d[(d.Volume > 10000) & (d.Close > 0) & ~d.index.isin(HOL)]
    r = d.Close.pct_change().dropna()
    bd = pd.bdate_range("1999-01-01", "2027-12-31")
    bd = bd[~bd.isin(HOL)]
    switch = [bd[bd.get_loc(bd[bd < pd.Timestamp(p.year, p.month, 1)][-3]) + 1] for p in pd.period_range("2000-09", "2027-01", freq="M")]
    r = r[~r.index.isin(switch)]
    return r[(r.index < SKIP[0]) | (r.index > SKIP[1])]


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean_pct=round(float(x.mean() * 100), 3), t=round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2)
                if len(x) > 2 else None)


res, pooled = {}, []
for name, (f, z) in MARKETS.items():
    r = ng_future() if f == "NGF_1d.csv" else eia(f)
    ph = pre_holiday_days(r.index)
    pos = r.index.get_indexer(ph.index)
    ev = pd.DataFrame({"ret": r.values[pos]}, index=ph.index)
    ev["z"] = known_at(z, pd.DatetimeIndex([r.index[i - 1] for i in pos]))
    ev = ev.dropna()
    hi, lo = ev.ret[ev.z >= 0], ev.ret[ev.z < 0]
    allv, k = ev.ret.values, len(hi)
    sims = np.array([(lambda p: allv[p[:k]].mean() - allv[p[k:]].mean())(rng.permutation(len(allv))) for _ in range(20000)])
    diff = hi.mean() - lo.mean()
    q = pd.qcut(ev.z, 3, labels=["fewest_shorts", "middle", "most_shorts"])
    row = dict(events=int(len(ev)), all=stats(ev.ret), more_shorts_than_usual=stats(hi), fewer_shorts_than_usual=stats(lo),
               diff_pct=round(float(diff * 100), 3), p_two_sided=round(float((np.abs(sims) >= abs(diff)).mean()), 4),
               thirds={k2: stats(g.ret) for k2, g in ev.groupby(q, observed=True)})
    for part, (a, b) in (("y1986_2005", ("1986", "2005")), ("y2006_2026", ("2006", "2026"))):
        x = ev.loc[a:b]
        row[part] = dict(more_shorts=stats(x.ret[x.z >= 0]), fewer_shorts=stats(x.ret[x.z < 0]))
    res[name] = row
    pooled.append(ev.assign(market=name))

P = pd.concat(pooled)
P = P[P.market != "natural_gas_future"]
hi, lo = P.ret[P.z >= 0], P.ret[P.z < 0]
res["pooled_gasoline_and_heating_oil"] = dict(more_shorts=stats(hi), fewer_shorts=stats(lo), diff_pct=round(float((hi.mean() - lo.mean()) * 100), 3))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for k, v in res.items():
    print("==", k)
    for kk, vv in v.items():
        print("  ", kk, vv)
