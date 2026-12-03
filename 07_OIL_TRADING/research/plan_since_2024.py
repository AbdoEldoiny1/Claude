"""The whole plan on a 31$ account from April 2024 to now: months no backtest here was fitted on.

Carry: long while the WTI curve is in backwardation (read once a month from Yahoo, see carry_yahoo.py; the live rule
reads it daily), flat otherwise. Pre-holiday trade: buy at the close of the session before the last session before a
NYMEX holiday, sell at the next close, on top of the carry position. Sizing as signal_today.py: exposure =
min(3, target / realized vol of the last 20 days), target 25% a year (low), 50% (medium) or 100% (high). Costs as everywhere
here: half-spread 0.035% per unit traded, 0.02% a day held. P&L on USO (rolled futures, as a CFD whose broker adjusts
at the roll; see roll_adjustment.py for what a broker that does not adjust costs).
    python3 plan_since_2024.py [output.json]     (default results/plan_since_2024.json; needs results/curve_monthly_yahoo.csv)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(HERE)
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "plan_since_2024.json")
HALF, SWAP, START, EQUITY = 0.00035, 0.0002, "2024-04-24", 31.0

uso = pd.read_csv(os.path.join(ROOT, "data", "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
r = uso.Close.pct_change()
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
M = pd.read_csv(os.path.join(ROOT, "results", "curve_monthly_yahoo.csv"), parse_dates=["last_trading_day"])
closes = r.index + pd.Timedelta(hours=16)
sig = pd.Series(np.nan, index=r.index)
for ltd, v in zip(M.last_trading_day, M.reading_pct):              # known at 18:00 New York on the last trading day
    k = closes.searchsorted(ltd + pd.Timedelta(hours=18), side="right")
    if np.isfinite(v) and k < len(sig):
        sig.iloc[k:] = float(v > 0)
sig = sig.shift(1)
pre = r.index.isin(pre_holiday_days(r.index).index)

res = {}
for risk, target in (("low_25pct", 0.25), ("medium_50pct", 0.5), ("high_100pct", 1.0)):
    e = np.minimum(3.0, target / rv.clip(lower=1e-6))
    pos = (sig * e).fillna(0.0)
    carry = pos * r - (pos - pos.shift(1).fillna(0.0)).abs() * HALF - pos.abs() * SWAP
    hol = pd.Series(np.where(pre, e * r - 2 * e * HALF - e * SWAP, 0.0), index=r.index).fillna(0.0)
    res[risk] = {}
    for name, x in (("carry_only", carry), ("carry_plus_holiday", carry + hol), ("holiday_only", hol)):
        x = x.loc[START:]
        eq = EQUITY * (1 + x).cumprod()
        res[risk][name] = dict(final=round(float(eq.iloc[-1]), 2), lowest=round(float(eq.min()), 2), lowest_on=str(eq.idxmin().date()),
                               max_drawdown=round(float((eq / eq.cummax() - 1).min()), 3),
                               by_year={str(y): round(float((1 + g).prod() - 1), 3) for y, g in x.groupby(x.index.year)})
    h = hol.loc[START:][pre[r.index >= pd.Timestamp(START)]]
    res[risk]["holiday_trades"] = dict(n=int(len(h)), winners=round(float((h > 0).mean()), 2), avg_pct_of_account=round(float(h.mean() * 100), 2))
res["period"] = [START, str(r.index[-1].date())]
res["USO_price"] = dict(start=round(float(uso.Close.loc[START:].iloc[0]), 2), end=round(float(uso.Close.iloc[-1]), 2))
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
print(json.dumps(res, indent=1))
