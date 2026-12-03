"""Turn the pre-holiday effect into a trade and stack it on the carry strategy.

Rules (nothing tuned; every exchange holiday is used, no cherry-picking):
  HOL_day     : on the last trading day before a NYMEX holiday, buy at the NY open, sell at the close (no swap).
  HOL_1night  : same day, but buy at the previous close (one night held, swap paid).
  CARRY       : long only when front WTI > second (yesterday's curve), sized by realized vol (carry_final.py).
  CARRY+HOL   : both positions added together.
P&L: USO (rolled WTI futures). Costs: half-spread 0.035% per unit traded, swap 0.02% per night per unit.
Sizing: exposure = min(2, 25% / realized vol) for both legs, so they are comparable.
IS 2006-2015, OOS 2016-2026 (2016-2024 for anything that uses the carry signal: the EIA curve ends 2024-04).
Also: how many days before the holiday should one enter? (cumulative return of the last k days, k = 1..5)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
HALF_SPREAD, SWAP = 0.00035, 0.0002
CUT = pd.Timestamp("2016-01-01")
rng = np.random.default_rng(7)

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
eia = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
uso = uso[(uso.index < "2020-03-15") | (uso.index > "2020-06-15")]
c, o = uso.Close, uso.Open
r = c.pct_change()
r_day = c / o - 1                                   # open -> close
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
size = np.minimum(2.0, 0.25 / rv)                   # vol-targeted exposure
pre = pd.Series(c.index.isin(pre_holiday_days(c.index).index), index=c.index)

back = (eia.RCLC1 - eia.RCLC2).reindex(c.index).ffill(limit=5)
carry_sig = (back > 0).astype(float).where(back.notna()).shift(1)
end_curve = eia.RCLC1.dropna().index[-1]

df = pd.DataFrame({"r": r, "r_day": r_day, "size": size, "pre": pre, "carry": carry_sig}).loc["2006-05-01":]
df = df.dropna(subset=["r", "r_day", "size"])


def leg_hol_day(d):
    e = d["size"] * d.pre
    return e * d.r_day - 2 * e * HALF_SPREAD


def leg_hol_night(d):
    e = d["size"] * d.pre
    return e * d.r - 2 * e * HALF_SPREAD - e * SWAP


def leg_carry(d):
    pos = (d.carry.fillna(0) * d["size"]).values
    prev = np.r_[0.0, pos[:-1]]
    return pd.Series(pos * d.r.values - np.abs(pos - prev) * HALF_SPREAD - np.abs(pos) * SWAP, index=d.index)


def stats(x, active=None):
    x = x.dropna()
    eq = (1 + x).cumprod()
    mu, sd = x.mean(), x.std()
    out = dict(ann_return=round(float(mu * 252), 4), ann_vol=round(float(sd * np.sqrt(252)), 4),
               sharpe=round(float(mu / sd * np.sqrt(252)), 2) if sd > 0 else None,
               t=round(float(mu / sd * np.sqrt(len(x))), 2) if sd > 0 else None,
               maxdd=round(float((eq / eq.cummax() - 1).min()), 3))
    if active is not None:
        a = x[active.reindex(x.index).fillna(False).astype(bool)]
        out.update(trades=int(len(a)), per_trade_pct=round(float(a.mean() * 100), 3), win=round(float((a > 0).mean()), 3))
    return out


res, series = {}, {}
full = df
curve = df.loc[:end_curve]
series["HOL_day"] = leg_hol_day(full)
series["HOL_1night"] = leg_hol_night(full)
series["CARRY"] = leg_carry(curve)
series["CARRY+HOL_day"] = series["CARRY"] + leg_hol_day(curve)
series["BUY_HOLD_1x"] = full.r - SWAP
for k, x in series.items():
    act = full.pre if k.startswith("HOL") else None
    res[k] = {"IS_2006_2015": stats(x[x.index < CUT], act), "OOS_2016_end": stats(x[x.index >= CUT], act),
              "period_end": str(x.index[-1].date())}

# correlation between the carry leg and the holiday leg (on holiday days)
h = leg_hol_day(curve)
res["corr_carry_vs_holiday_on_holiday_days"] = round(float(np.corrcoef(series["CARRY"][curve.pre], h[curve.pre])[0, 1]), 3)

# how many days before the holiday should one be long? cumulative close-to-close return of the last k sessions
win = {}
pos = np.flatnonzero(df.pre.values)
for k in range(1, 6):
    x = np.array([np.prod(1 + df.r.values[p - k + 1:p + 1]) - 1 for p in pos if p - k + 1 >= 0])
    win[f"last_{k}_days"] = dict(mean_pct=round(float(x.mean() * 100), 3),
                                 t=round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2),
                                 per_day_pct=round(float(x.mean() * 100 / k), 3))
res["entry_window"] = win

# unsized (1x) daytime trade: per-trade stats by period, after publication (Quantpedia, 2024-10-14), by year
x1 = (df.r_day - 2 * HALF_SPREAD)[df.pre]
tt = lambda x: round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2)
res["HOL_day_1x_net"] = {p: dict(n=int(len(x)), per_trade_pct=round(float(x.mean() * 100), 3), t=tt(x),
                                 win=round(float((x > 0).mean()), 3))
                         for p, x in {"2006_2015": x1[x1.index < CUT], "2016_end": x1[x1.index >= CUT],
                                      "after_publication_2024_10": x1[x1.index > "2024-10-14"], "all": x1}.items()}
yr = x1.groupby(x1.index.year).sum()
res["HOL_day_1x_by_year_pct"] = {int(k): round(float(v * 100), 2) for k, v in yr.items()}
res["HOL_day_1x_positive_years"] = f"{int((yr > 0).sum())} of {len(yr)}"

# $31 account: block bootstrap of OOS daily returns, risk expressed as multiples of the 25%-vol sizing
mc = []
for name in ("HOL_day", "CARRY", "CARRY+HOL_day"):
    base = series[name][series[name].index >= CUT].values
    for mult in (1, 2, 4):
        daily = base * mult
        for horizon in (63, 252):
            ends = np.empty(20000)
            for p in range(20000):
                idx = np.concatenate([np.arange(s, s + 20) for s in rng.integers(0, len(daily) - 20, horizon // 20 + 1)])[:horizon]
                path = np.cumprod(1 + daily[idx]) * 31
                ends[p] = 0.0 if (path < 31 * 0.2).any() else path[-1]
            mc.append(dict(strategy=name, risk_mult=mult, days=horizon, median=round(float(np.median(ends)), 2),
                           p10=round(float(np.quantile(ends, .1)), 2), p90=round(float(np.quantile(ends, .9)), 2),
                           p_double=round(float((ends >= 62).mean()), 4), p_10k=float((ends >= 10000).mean()),
                           p_ruin=round(float((ends == 0).mean()), 4)))
res["account_31usd_monte_carlo"] = mc
json.dump(res, open(os.path.join(OUT, "holiday_overlay.json"), "w"), indent=1)

for k in series:
    print(f"{k:14s} IS  {res[k]['IS_2006_2015']}\n{'':14s} OOS {res[k]['OOS_2016_end']}  (to {res[k]['period_end']})")
print("corr carry vs holiday leg on holiday days:", res["corr_carry_vs_holiday_on_holiday_days"])
print("entry window:", json.dumps(win))
print(pd.DataFrame(mc).to_string(index=False))
