"""Is the carry rule a WTI accident? The same rule on three other NYMEX energy futures the WTI research never touched.

Rule exactly as carry_final.py, nothing re-fitted: long while contract 1 settles above contract 2 (yesterday), flat
otherwise; size min(2, 25% / realized vol of the last 20 days); half-spread 0.035% per unit traded; 0.02% a day held.
P&L on the rolled front future: the day contract 1 changes, the new contract is measured against its own previous
settlement (what USO earns, or a CFD whose broker adjusts at the roll).
Markets (EIA daily settlements of contracts 1 and 2, to April 2024):
  heating oil / ULSD (1994-2024)  expires on the last business day of the month before delivery
  RBOB gasoline (2005-2024)       same expiry; its spread also swings with the summer/winter grade change
  Henry Hub natural gas (1994-)   expires 3 business days before the delivery month; its spread is mostly the season
                                  (winter contracts cost more), so 'backwardation' says less about tight supply there
  WTI, for reference.
The switch days follow those expiry rules; checked in the data (the day's jump vs yesterday's C2/C1 spread: slope near 1
on the switch day, near 0 the days around it).
Periods as for WTI (2006-2015 / 2016-2024) plus 1994-2005 where there is data. Benchmark: always long, same series and
sizing. Pooled: the equal-weight average of the three new markets' daily results (each is sized to the same risk).
Exploratory, added after seeing the plain results: long when the spread is more backwardated than the same calendar
month's average over the previous 3 or 5 years (an attempt to take the season out of gasoline and gas).
    python3 carry_other_energy.py [output.json]   (default results/carry_other_energy.json; data/eia/*.xls from
                                                    eia.gov/dnav/pet/hist_xls and eia.gov/dnav/ng/hist_xls)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402

ROOT = os.path.dirname(HERE)
EIA, OUT = os.path.join(ROOT, "data", "eia"), os.path.join(ROOT, "results")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "carry_other_energy.json")
HALF_SPREAD, SWAP_DAY, TARGET = 0.00035, 0.0002, 0.25
MARKETS = {"heating_oil": ("EER_EPD2F_PE1_Y35NY_DPGd.xls", "EER_EPD2F_PE2_Y35NY_DPGd.xls", "month_start"),
           "gasoline_RBOB": ("EER_EPMRR_PE1_Y35NY_DPGd.xls", "EER_EPMRR_PE2_Y35NY_DPGd.xls", "month_start"),
           "natural_gas": ("RNGC1d.xls", "RNGC2d.xls", "natgas"),
           "WTI_reference": ("RCLC1d.xls", "RCLC2d.xls", "wti")}
PERIODS = {"y1994_2005": ("1994-06-01", "2005-12-31"), "y2006_2015": ("2006-01-01", "2015-12-31"), "y2016_2024": ("2016-01-01", "2024-04-05")}
hol = nymex_holidays("1993-01-01", "2025-01-01").index
bd = pd.bdate_range("1993-01-01", "2025-01-01")
bd = bd[~bd.isin(hol)]


def read(f):
    y = pd.read_excel(os.path.join(EIA, f), sheet_name="Data 1", skiprows=2)
    return pd.Series(y.iloc[:, 1].values, index=pd.to_datetime(y.iloc[:, 0])).dropna()


def switch_day(p, rule):
    first = pd.Timestamp(p.year, p.month, 1)
    if rule == "month_start":                                       # day after the last business day of the month before
        return bd[bd >= first][0]
    if rule == "natgas":                                            # day after 3 business days before the month
        return bd[bd.get_loc(bd[bd < first][-3]) + 1]
    d25 = pd.Timestamp(p.year, p.month, 25)                         # WTI: day after 3 (or 4) business days before the 25th
    prior = bd[bd < d25]
    return bd[bd.get_loc(prior[-3] if d25 in bd else prior[-4]) + 1]


def seasonal_ref(sp, years):
    """Average log(C1/C2) of the same calendar month over the previous `years` years (past data only)."""
    tab = sp.groupby([sp.index.year, sp.index.month]).mean().unstack()
    ref = tab.shift(1).rolling(years, min_periods=3).mean()
    return pd.Series([ref.at[y, m] if y in ref.index else np.nan for y, m in zip(sp.index.year, sp.index.month)], index=sp.index)


def run(s, ret):
    rv = (ret.rolling(20).std() * np.sqrt(252)).shift(1)
    pos = (s * np.minimum(2.0, TARGET / rv.clip(lower=1e-6))).fillna(0.0)
    prev = pos.shift(1).fillna(0.0)
    return pos * ret - (pos - prev).abs() * HALF_SPREAD - pos.abs() * SWAP_DAY


def stats(x):
    x = x.dropna()
    if len(x) < 250:
        return None
    eq = (1 + x).cumprod()
    return dict(years=round(len(x) / 252, 1), ann_return=round(float(x.mean() * 252), 4), sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2),
                t=round(float(x.mean() / x.std() * np.sqrt(len(x))), 2), maxdd=round(float((eq / eq.cummax() - 1).min()), 3))


res, daily = {}, {}
for name, (f1, f2, rule) in MARKETS.items():
    c = pd.concat([read(f1), read(f2)], axis=1, keys=["C1", "C2"], sort=True).dropna()
    c = c[(c > 0).all(axis=1)].loc["1994-03-01":]
    sw = pd.DatetimeIndex(sorted({c.index[k] for k in (c.index.searchsorted(switch_day(p, rule)) for p in
                                  pd.period_range(c.index[0].to_period("M") + 1, c.index[-1].to_period("M"), freq="M")) if 0 < k < len(c)}))
    jump, spr = np.log(c.C1 / c.C1.shift(1)), np.log(c.C2 / c.C1).shift(1)
    check = {}
    for off in (-1, 0, 1):
        k = c.index.get_indexer(sw) + off
        k = k[(k >= 1) & (k < len(c))]
        x, y = spr.iloc[k].values, jump.iloc[k].values
        ok = np.isfinite(x) & np.isfinite(y)
        check[f"day_{off:+d}"] = round(float(np.polyfit(x[ok], y[ok], 1)[0]), 2)
    rolled = c.C1.pct_change()
    m = c.index.isin(sw)
    rolled[m] = (c.C1 / c.C2.shift(1) - 1)[m]
    sig = (c.C1 > c.C2).astype(float).shift(1)
    strat, always = run(sig, rolled), run(pd.Series(1.0, index=rolled.index), rolled)
    daily[name] = strat
    row = dict(data=[str(c.index[0].date()), str(c.index[-1].date())], switch_day_check_slope=check)
    for pk, (a, b) in PERIODS.items():
        st = stats(strat.loc[a:b])
        if st:
            row[pk] = dict(carry=st, always_long=stats(always.loc[a:b]), long_share=round(float(sig.loc[a:b].mean()), 2))
    sp = np.log(c.C1 / c.C2)
    for yrs in (3, 5):
        ref = seasonal_ref(sp, yrs)
        x = run(((sp - ref) > 0).astype(float).where(ref.notna()).shift(1), rolled)
        row.setdefault("exploratory_seasonal_sharpe", {})[f"vs_same_month_last_{yrs}y"] = {
            pk: (stats(x.loc[a:b]) or {}).get("sharpe") for pk, (a, b) in PERIODS.items()}
    res[name] = row

new3 = pd.concat({k: daily[k] for k in ("heating_oil", "gasoline_RBOB", "natural_gas")}, axis=1, sort=True)
all4 = pd.concat([new3, daily["WTI_reference"].rename("WTI_reference")], axis=1, sort=True)
for label, frame in (("pooled_3_new_markets", new3), ("pooled_with_WTI", all4)):
    pooled = frame.mean(axis=1, skipna=True)
    res[label] = {pk: stats(pooled.loc[a:b]) for pk, (a, b) in PERIODS.items()}
    res[label]["y2006_2024"] = stats(pooled.loc["2006-01-01":"2024-04-05"])
res["pooled_3_new_markets_without_natural_gas"] = {pk: stats(new3[["heating_oil", "gasoline_RBOB"]].mean(axis=1, skipna=True).loc[a:b])
                                                   for pk, (a, b) in PERIODS.items()}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for name, row in res.items():
    print("==", name, row.get("data", ""), row.get("switch_day_check_slope", ""))
    for pk in list(PERIODS) + ["y2006_2024"]:
        v = row.get(pk)
        if not v:
            continue
        if "carry" in v:
            cr, al = v["carry"], v["always_long"]
            print(f"   {pk}: carry sharpe {cr['sharpe']:+.2f} (t {cr['t']:+.2f}) ann {cr['ann_return']*100:+.1f}% dd {cr['maxdd']:.2f} long {v['long_share']:.0%}"
                  f" | always long sharpe {al['sharpe']:+.2f} ann {al['ann_return']*100:+.1f}%")
        else:
            print(f"   {pk}: sharpe {v['sharpe']:+.2f} (t {v['t']:+.2f}) ann {v['ann_return']*100:+.1f}% dd {v['maxdd']:.2f}")
    if "exploratory_seasonal_sharpe" in row:
        print("   exploratory, season taken out:", row["exploratory_seasonal_sharpe"])
