"""How much of the carry strategy depends on the broker adjusting positions when the CFD moves to the next contract.

A WTI CFD follows the front future and moves to the next contract a few days before expiry. In backwardation the next
contract is cheaper, so the CFD price drops at that moment. A broker that ADJUSTS credits open longs with the gap (and
debits shorts): the position then earns what a rolled futures position earns (what USO earns, what every backtest here
uses). A broker that does NOT adjust lets the drop hit the position: a long loses the gap every month the curve is in
backwardation, which is exactly when the carry rule is long.
Same rule, sizing and costs as carry_final.py, on the front WTI future two ways:
  rolled    : the day the front contract changes, the new contract is measured against its own previous settlement
  as quoted : the front price as it is shown, so the roll gap lands on the position (no adjustment)
2006-2024: EIA C1/C2 settlements, the real daily rule. 2024-04..2026-12: Yahoo's CL=F (as quoted), and rolled by adding
back the monthly reading of carry_yahoo.py on the switch day; the monthly signal of carry_yahoo.py. That reading is off on
some weekend expiries (2025-06: the reopen came after a weekend of war news), so USO, a real fund that rolls its futures
(its own roll days and fees), is shown as a second 'adjusted' measure.
    python3 roll_adjustment.py [output.json]     (default results/roll_adjustment.json; needs results/curve_monthly_yahoo.csv)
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
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "roll_adjustment.json")
HALF_SPREAD, SWAP_DAY, TARGET = 0.00035, 0.0002, 0.25

hol = nymex_holidays("1999-01-01", "2027-12-31").index
bd = pd.bdate_range("1999-01-01", "2027-12-31")
bd = bd[~bd.isin(hol)]
ltd = []
for per in pd.period_range("2000-10", "2026-12", freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = bd[bd < d25]
    ltd.append(prior[-3] if d25 in bd else prior[-4])
switch = pd.DatetimeIndex([bd[bd.get_loc(x) + 1] for x in ltd])     # Yahoo and EIA move to the next contract this day


def run(s, ret):
    rv = (ret.rolling(20).std() * np.sqrt(252)).shift(1)
    pos = (s.reindex(ret.index) * np.minimum(2.0, TARGET / rv.clip(lower=1e-6))).fillna(0.0)
    prev = pos.shift(1).fillna(0.0)
    return pos * ret - (pos - prev).abs() * HALF_SPREAD - pos.abs() * SWAP_DAY


def stats(x):
    x = x.dropna()
    eq = (1 + x).cumprod()
    return dict(days=int(len(x)), ann_return=round(float(x.mean() * 252), 4), sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2),
                total_return=round(float(eq.iloc[-1] - 1), 3), maxdd=round(float((eq / eq.cummax() - 1).min()), 3))


res = {}
# 1) 2006-2024, real curve ------------------------------------------------------------------------------------------
cv = pd.read_csv(os.path.join(DATA, "eia", "eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
cv = cv[["RCLC1", "RCLC2"]].dropna()
cv = cv[(cv > 0).all(axis=1)]                                       # drops 2020-04-20 (front month below zero)
quoted = cv.RCLC1.pct_change()
rolled = quoted.copy()
m = cv.index.isin(switch)
rolled[m] = (cv.RCLC1 / cv.RCLC2.shift(1) - 1)[m]
sig = (cv.RCLC1 > cv.RCLC2).astype(float).shift(1)                   # yesterday's curve, as in carry_final.py
gap = np.log(cv.RCLC2 / cv.RCLC1).reindex(pd.DatetimeIndex(ltd)).dropna()
for a, b in (("2006-05-01", "2015-12-31"), ("2016-01-01", "2024-04-05")):
    ro, qu = stats(run(sig, rolled).loc[a:b]), stats(run(sig, quoted).loc[a:b])
    g = gap.loc[a:b]
    long_at_roll = sig.reindex(g.index).fillna(0) > 0
    res[f"real_curve_{a[:4]}_{b[:4]}"] = dict(
        rolled_broker_adjusts=ro, as_quoted_no_adjustment=qu, lost_per_year=round(ro["ann_return"] - qu["ann_return"], 4),
        rolls_while_long=int(long_at_roll.sum()), avg_gap_pct_at_those_rolls=round(float(g[long_at_roll].mean() * 100), 2))

# 2) 2024-04 .. 2026-12, Yahoo CL=F and the monthly reading of carry_yahoo.py -------------------------------------
d = pd.read_csv(os.path.join(DATA, "CLF_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
M = pd.read_csv(os.path.join(OUT, "curve_monthly_yahoo.csv"), parse_dates=["last_trading_day"])
M = M[M.last_trading_day >= "2024-04-01"].dropna(subset=["reading_pct"])
quoted_y = d.Close.pct_change().loc["2024-03-01":]
rolled_y = quoted_y.copy()
s = pd.Series(np.nan, index=quoted_y.index)
for t, v in zip(M.last_trading_day, M.reading_pct):
    nxt = bd[bd.get_loc(t) + 1]
    if nxt in rolled_y.index:
        rolled_y[nxt] = (1 + quoted_y[nxt]) * np.exp(v / 100) - 1    # add back log(C1/C2) of the switch
        s.loc[nxt:] = float(v > 0)                                  # known at 18:00 on the LTD -> held from LTD+1's close
s = s.shift(1)
start = M.last_trading_day.iloc[0] + pd.Timedelta(days=2)
long_roll = s.reindex([bd[bd.get_loc(t) + 1] for t in M.last_trading_day]).fillna(0).values > 0
uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index().Close.pct_change()
su = s.reindex(uso.index).ffill()
for name, (a, b) in (("2024_2026", (start, None)), ("2024_2025", (start, "2025-12-31")), ("2026", ("2026-01-01", None))):
    ro, qu, us = stats(run(s, rolled_y).loc[a:b]), stats(run(s, quoted_y).loc[a:b]), stats(run(su, uso).loc[a:b])
    sel = (M.last_trading_day >= pd.Timestamp(a) - pd.Timedelta(days=2)).values & ((M.last_trading_day <= pd.Timestamp(b)).values if b else True)
    res[f"yahoo_{name}"] = dict(rolled_broker_adjusts=ro, USO_a_real_rolled_fund=us, as_quoted_no_adjustment=qu,
                                lost_per_year=round(ro["ann_return"] - qu["ann_return"], 4),
                                lost_per_year_vs_USO=round(us["ann_return"] - qu["ann_return"], 4),
                                rolls_while_long=int((long_roll & sel).sum()),
                                avg_gap_pct_at_those_rolls=round(float(-M.reading_pct.values[long_roll & sel].mean()), 2))
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for k, v in res.items():
    ro, qu = v["rolled_broker_adjusts"], v["as_quoted_no_adjustment"]
    print(f"{k:24s} adjusted: sharpe {ro['sharpe']:+.2f} ann {ro['ann_return']*100:+.1f}% | NOT adjusted: sharpe {qu['sharpe']:+.2f} "
          f"ann {qu['ann_return']*100:+.1f}% | lost {v['lost_per_year']*100:.1f}%/yr | {v['rolls_while_long']} rolls while long, "
          f"avg gap {v['avg_gap_pct_at_those_rolls']:+.2f}%" + (f" | vs USO: lost {v['lost_per_year_vs_USO']*100:.1f}%/yr" if "lost_per_year_vs_USO" in v else ""))
