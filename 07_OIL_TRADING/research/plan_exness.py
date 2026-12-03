"""The whole plan on a 31$ account, priced on Exness's own USOIL quotes (what the account would have seen there).

Carry: long while the WTI curve is in backwardation, flat otherwise. The curve is read daily from EIA (to 2024-04),
then once a month from Yahoo (carry_yahoo.py; the live rule in signal_today.py reads it daily). Marked every day at
15:59 New York on Exness's mid: a settlement (14:30) is acted on at that day's 15:59 mark, a Yahoo reading (18:00)
at the next day's.
Pre-holiday trade, the same-day version (exness_practical.py): on the last session before a NYMEX holiday buy at the
ask at 11:00 New York, sell at the bid at 14:25, on top of the carry position; skipped when that session closes early
(Dec 24, Jul 3), as signal_today.py does.
Sizing as signal_today.py: exposure = min(3, target / realized vol of the last 20 days), target 25% a year (low),
50% (medium) or 100% (high).
Costs: Exness's own spread (half of ask - bid at 15:59, per unit traded). Swap: none (a swap-free account) or the
0.02% a day of the other tests. Exness's real swap is not in its public data; if it pays longs in backwardation the
carry does better than here, if it charges more than 0.02% a day it does worse.
Exness's price leaves the roll yield out (exness_price_construction.py), so this is lower than plan_since_2024.py,
which assumes a CFD that follows the futures.
    python3 plan_exness.py [output.json]     (default results/plan_exness.json; needs data/exness, results/curve_monthly_yahoo.csv)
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
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "plan_exness.json")
EQUITY, SWAP = 31.0, 0.0002
EARLY = {(12, 24), (7, 3)}

files = sorted(glob.glob(os.path.join(ROOT, "data", "exness", "days", "*_BID.parquet")))
m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True)
m = m.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
m["ny"] = pd.DatetimeIndex(m.ts).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
T = m.ny.values

hol = nymex_holidays("2018-01-01", "2027-12-31").index
td = pd.bdate_range("2019-02-20", m.ny.iloc[-1].normalize())
td = td[~td.isin(hol)]


def at(t, stale=5):
    j = int(np.searchsorted(T, np.datetime64(t)))
    return j if j < len(T) and T[j] <= np.datetime64(t + pd.Timedelta(minutes=stale)) else None


rows = []
for d in td:                                                        # the daily mark: first quote at/after 15:59
    j = at(d + pd.Timedelta(hours=15, minutes=59))
    if j is not None:
        rows.append((d, (m.bc.iloc[j] + m.ac.iloc[j]) / 2, (m.ac.iloc[j] - m.bc.iloc[j]) / 2))
X = pd.DataFrame(rows, columns=["d", "mid", "half"]).set_index("d")
r = X.mid.pct_change()
half = (X.half / X.mid)
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)

eia = pd.read_csv(os.path.join(ROOT, "data", "eia", "eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
c = eia[["RCLC1", "RCLC2"]].dropna()
known = (c.RCLC1 > c.RCLC2).astype(float).reindex(X.index).ffill(limit=5)   # what is known at each mark
Y = pd.read_csv(os.path.join(ROOT, "results", "curve_monthly_yahoo.csv"), parse_dates=["last_trading_day"])
end_eia = c.index[-1]
for ltd, v in zip(Y.last_trading_day, Y.reading_pct):              # known at 18:00 on the last trading day
    if ltd < end_eia or not np.isfinite(v):
        continue
    known.iloc[X.index.searchsorted(ltd, side="right"):] = float(v > 0)   # from the next day's mark on
sig = known.shift(1).fillna(0.0)                                    # held from one mark to the next

pre = pre_holiday_days(td)
hol_ret = pd.Series(0.0, index=X.index)
for P in pre.index:
    if P not in X.index or (P.month, P.day) in EARLY:              # short sessions are skipped (signal_today.py)
        continue
    a = at(P + pd.Timedelta(hours=11))
    b = at(P + pd.Timedelta(hours=14, minutes=25))
    if a is not None and b is not None:
        hol_ret[P] = m.bo.iloc[b] / m.ao.iloc[a] - 1                 # in at the ask, out at the bid


def run(target, swap, start):
    e = np.minimum(3.0, target / rv.clip(lower=1e-6))
    pos = (sig * e).fillna(0.0)
    carry = pos * r - (pos - pos.shift(1).fillna(0.0)).abs() * half - pos * swap
    hol = (e.fillna(0.0) * hol_ret)
    out = {}
    for name, x in (("carry_only", carry), ("carry_plus_holiday", carry + hol), ("holiday_only", hol)):
        x = x.fillna(0.0).loc[start:]
        eq = EQUITY * (1 + x).cumprod()
        out[name] = dict(final=round(float(eq.iloc[-1]), 2), lowest=round(float(eq.min()), 2), lowest_on=str(eq.idxmin().date()),
                         max_drawdown=round(float((eq / eq.cummax() - 1).min()), 3),
                         by_year={str(y): round(float((1 + g).prod() - 1), 3) for y, g in x.groupby(x.index.year)})
    h = hol.loc[start:][hol_ret.loc[start:] != 0]
    out["holiday_trades"] = dict(n=int(len(h)), winners=round(float((h > 0).mean()), 2), avg_pct_of_account=round(float(h.mean() * 100), 2))
    return out


res = {"data": dict(first_mark=str(X.index[0].date()), last_mark=str(X.index[-1].date()), eia_curve_to=str(end_eia.date()),
                    median_half_spread_pct=round(float(half.median() * 100), 4))}
for start in ("2019-03-20", "2024-04-24"):
    res[f"from_{start}"] = {}
    for swap_name, sw in (("swap_free", 0.0), ("swap_0.02pct_a_day", SWAP)):
        res[f"from_{start}"][swap_name] = {risk: run(t, sw, start) for risk, t in (("low_25pct", 0.25), ("medium_50pct", 0.5), ("high_100pct", 1.0))}
# the holiday trade alone at larger sizes: a few hours, out before the closure, so it can carry more than the carry
# can. Same volatility rule, higher target and cap. Spring 2020 is in: Good Friday 2020 (OPEC+ meeting that day)
# fell 8.3% in the window, when realized volatility was 140%, so the rule had cut the size.
hol_events = hol_ret[hol_ret != 0]
res["holiday_only_by_size"] = {}
for target, cap in ((0.25, 3.0), (0.5, 3.0), (1.0, 3.0), (2.0, 6.0)):
    e = np.minimum(cap, target / rv.clip(lower=1e-6)).reindex(hol_events.index)
    row = {}
    for start in ("2019-03-20", "2024-04-24"):
        x = (e * hol_events).loc[start:].dropna()
        eq = EQUITY * (1 + x).cumprod()
        peak = np.maximum.accumulate(np.r_[EQUITY, eq.values])[1:]
        row[f"from_{start}"] = dict(final=round(float(eq.iloc[-1]), 2), trades=int(len(x)),
                                    worst_trade_pct=round(float(x.min() * 100), 1),
                                    max_drawdown_pct=round(float((eq.values / peak - 1).min() * 100), 1),
                                    typical_size_x=round(float(e.loc[start:].median()), 1))
    res["holiday_only_by_size"][f"target_{int(target * 100)}pct_cap_{cap:g}x"] = row
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for start in ("2019-03-20", "2024-04-24"):
    for swap_name in ("swap_free", "swap_0.02pct_a_day"):
        for risk, v in res[f"from_{start}"][swap_name].items():
            print(f"{start} {swap_name:18s} {risk:13s} carry {v['carry_only']['final']:7.2f}  carry+holiday {v['carry_plus_holiday']['final']:7.2f}"
                  f"  holiday only {v['holiday_only']['final']:6.2f}  lowest {v['carry_plus_holiday']['lowest']:6.2f}"
                  f"  maxDD {v['carry_plus_holiday']['max_drawdown']:+.2f}  trades {v['holiday_trades']}")
for k, v in res["holiday_only_by_size"].items():
    print("holiday only", k, v)
