"""Carry on the years the EIA curve does not cover (2024-04 .. 2026-11), with the curve read from the CFD itself.

The carry rule needs front vs second WTI future every day. EIA stopped publishing futures prices in April 2024, so
every carry backtest so far ends there. But the CFD (Dukascopy LIGHTCMDUSD) jumps from one contract to the next once
a month, and that jump is log(C2/C1) at that moment (found by intraday_hourly.py -> cfd_roll_gaps.csv).
  monthly proxy: long from one roll to the next if that roll's jump was negative (next contract cheaper = backwardation)
1) 2018-01 .. 2024-04: how close is the monthly proxy to the real daily signal? Days in agreement, and the result of
   the strategy with each. 'EIA monthly' samples the real curve on the same roll dates, to split the loss from
   reading the curve once a month from the loss from measuring it on the CFD.
2) 2024-04 .. 2026-11: the carry strategy on data it has never seen, with the monthly proxy.
0) (EIA only, 2006-2024, runs without the CFD data) how fast must the signal be acted on? The daily rule acted on
   1..20 days late, and the curve read once a month (3 days before expiry, as the CFD does, or on the last day).
P&L, sizing and costs exactly as carry_final.py: USO daily, size min(2, 25% / realized vol), half-spread 0.035%
per unit traded, swap 0.02% per day held. Signals are used from the first USO close after they are known.
    python3 carry_oos.py [cfd_roll_gaps.csv] [output.json]   (defaults: results/cfd_roll_gaps.csv, results/carry_oos.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
GAPS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "cfd_roll_gaps.csv")
OUTJ = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "carry_oos.json")
HALF_SPREAD, SWAP_DAY, TARGET = 0.00035, 0.0002, 0.25

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
r = uso.Close.pct_change()
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
eia = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
back = (eia.RCLC1 - eia.RCLC2).reindex(r.index).ffill(limit=5)
end_eia = eia.RCLC1.dropna().index[-1]
true_sig = (back > 0).astype(float).where(back.notna()).shift(1)    # yesterday's curve, as in carry_final.py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays  # noqa: E402


def run(s):
    pos = (s * np.minimum(2.0, TARGET / rv.clip(lower=1e-6))).fillna(0.0)
    prev = pos.shift(1).fillna(0.0)
    return pos * r - (pos - prev).abs() * HALF_SPREAD - pos.abs() * SWAP_DAY


def sharpe(x):
    x = x.dropna()
    return round(float(x.mean() / x.std() * np.sqrt(252)), 2)


# 0) speed: acting late, and reading the curve once a month --------------------------------------------------------
res = {"speed": {}}
raw_sig = (back > 0).astype(float).where(back.notna())
for lag in (1, 2, 3, 5, 10, 20):
    x = run(raw_sig.shift(lag)).loc["2006-05-01":end_eia]
    res["speed"][f"act_{lag}_days_late"] = dict(all=sharpe(x), y2006_2015=sharpe(x.loc[:"2015"]), y2016_2024=sharpe(x.loc["2016":]))
hol = nymex_holidays("2005-01-01", "2025-01-01").index
td = pd.bdate_range("2005-01-01", "2025-01-01")
td = td[~td.isin(hol)]
for before in (3, 0):
    s0 = pd.Series(np.nan, index=r.index)
    for per in pd.period_range("2006-01", str(end_eia.to_period("M") - 1), freq="M"):
        d25 = pd.Timestamp(per.year, per.month, 25)
        prior = td[td < d25]
        d = td[td.get_loc(prior[-3] if d25 in td else prior[-4]) - before]
        if np.isfinite(back.get(d, np.nan)):
            s0.loc[d:] = float(back[d] > 0)
    x = run(s0.shift(1)).loc["2006-05-01":end_eia]
    res["speed"][f"read_monthly_{before}_days_before_expiry"] = dict(all=sharpe(x), y2006_2015=sharpe(x.loc[:"2015"]),
                                                                     y2016_2024=sharpe(x.loc["2016":]))
print(json.dumps(res["speed"]))
if not os.path.exists(GAPS):
    json.dump(res, open(OUTJ, "w"), indent=1)
    sys.exit(f"no {GAPS} yet (run intraday_hourly.py on the Dukascopy data first); saved part 0 only")

g = pd.read_csv(GAPS, parse_dates=["last_trading_day", "roll_bar_new_york"]).sort_values("roll_bar_new_york")
closes = r.index + pd.Timedelta(hours=16)                           # USO closes at 16:00 New York


def monthly(values):
    """Step series on USO dates: the latest roll's reading, from the first close after the roll, used the next day."""
    s = pd.Series(np.nan, index=r.index)
    for t, v in zip(g.roll_bar_new_york, values):
        k = closes.searchsorted(t, side="right")
        if k < len(s) and np.isfinite(v):
            s.iloc[k:] = float(v < 0)                               # next contract cheaper -> backwardation -> long
    return s.shift(1)


sig = {"daily_EIA (the real rule)": true_sig, "monthly_EIA (real curve, read at the rolls)": monthly(g.eia_c2_c1_log.values),
       "monthly_CFD (CFD roll gap)": monthly(g.gap_log.values), "always_long": pd.Series(1.0, index=r.index)}


def stats(x):
    x = x.dropna()
    if len(x) < 20:
        return None
    eq = (1 + x).cumprod()
    return dict(days=int(len(x)), ann_return=round(float(x.mean() * 252), 4), ann_vol=round(float(x.std() * np.sqrt(252)), 4),
                sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2), t=round(float(x.mean() / x.std() * np.sqrt(len(x))), 2),
                maxdd=round(float((eq / eq.cummax() - 1).min()), 3), in_market=round(float((x.abs() > 1e-12).mean()), 2))


start = max(pd.Timestamp("2018-02-01"), g.roll_bar_new_york.min().normalize() + pd.Timedelta(days=1))   # first reading known
P1 = (start, end_eia)
P2 = (end_eia + pd.Timedelta(days=1), r.index[-1])
res["periods"] = dict(check=[str(P1[0].date()), str(P1[1].date())], fresh=[str(P2[0].date()), str(P2[1].date())])
m = true_sig.loc[P1[0]:P1[1]].notna()
for k, s in sig.items():
    x = run(s)
    no_data = "EIA" in k                                             # the EIA curve has nothing after 2024-04
    res[k] = dict(check_2018_2024=stats(x.loc[P1[0]:P1[1]]), fresh_2024_2026=None if no_data else stats(x.loc[P2[0]:P2[1]]),
                  agreement_with_daily_rule=round(float((s.loc[P1[0]:P1[1]][m] == true_sig.loc[P1[0]:P1[1]][m]).mean()), 3),
                  long_share_fresh=None if no_data else round(float(s.loc[P2[0]:P2[1]].mean()), 2))
res["USO_buy_and_hold_1x"] = dict(check_2018_2024=stats(r.loc[P1[0]:P1[1]]), fresh_2024_2026=stats(r.loc[P2[0]:P2[1]]))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for k, v in res.items():
    if k in ("periods", "speed"):
        print(v)
        continue
    a, b = v["check_2018_2024"], v["fresh_2024_2026"]
    print(f"{k:44s} agree={v.get('agreement_with_daily_rule')} | 2018-24 sharpe={a and a['sharpe']} ann={a and a['ann_return']} dd={a and a['maxdd']}"
          f" | 2024-26 sharpe={b and b['sharpe']} ann={b and b['ann_return']} dd={b and b['maxdd']} long={v.get('long_share_fresh')}")
