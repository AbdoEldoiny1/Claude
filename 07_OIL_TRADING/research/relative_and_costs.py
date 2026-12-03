"""Phase A4: three practical 'small edges' a CFD trader can actually use.

1) WEEKEND: oil from Friday close to Monday open (USO). If it is negative or ~0, a long-holding strategy
   could go flat for the weekend and save the triple swap.
2) BRENT-WTI relative value (two CFDs: UKOIL and USOIL). USO and BNO both close at 16:00 New York time,
   so their prices are synchronous (no fake mean reversion from different closing times).
   Signal: z-score of log(BNO/USO) against its 20- or 60-day mean; long the laggard, short the leader
   for h = 5, 10 or 20 days. Costs: 0.07% spread per leg per trade, 0.02% swap per leg per day.
   IS 2010-2017, OOS 2018-2026. Family-wise null over the 6 variants by circular shifts of the signal.
3) SWAP-FREE: the carry strategy (carry_final.py rule, vol-sized) with and without the 0.02%/day swap,
   to show how much an Islamic / swap-free account is worth to a long-holding strategy.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
rng = np.random.default_rng(41)
etf = lambda f: pd.read_csv(os.path.join(DATA, f), parse_dates=["Date"]).set_index("Date").sort_index()
uso, bno = etf("USO_1d.csv"), etf("BNO_1d.csv")
skip = lambda x: x[(x.index < "2020-03-15") | (x.index > "2020-06-15")]
tt = lambda x: float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(len(x)))
res = {}

# 1) weekend ------------------------------------------------------------------------------------
u = skip(uso)
gap = (u.Open / u.Close.shift(1) - 1)
gap_wk = gap[(u.index.dayofweek == 0) & (pd.Series(u.index, index=u.index).diff().dt.days.values >= 3)].dropna()
gap_wd = gap[(u.index.dayofweek.isin([1, 2, 3, 4]))].dropna()
res["weekend_gap_Fri_close_to_Mon_open"] = dict(n=len(gap_wk), mean_pct=round(gap_wk.mean() * 100, 3), t=round(tt(gap_wk), 2))
res["weekday_overnight_gap"] = dict(n=len(gap_wd), mean_pct=round(gap_wd.mean() * 100, 3), t=round(tt(gap_wd), 2))
res["weekend_note"] = ("going flat Fri->Mon saves ~0.04% swap (3 of 7 nights) but costs 0.07% spread; "
                       "worth it only if the weekend gap averages below about -0.03%")

# 2) Brent-WTI relative value --------------------------------------------------------------------
px = pd.DataFrame({"u": uso.Close, "b": bno.Close}).dropna()
px = skip(px)
ru, rb = px.u.pct_change(), px.b.pct_change()
spread_ret = (rb - ru)                      # long Brent / short WTI, daily
lr = np.log(px.b / px.u)
CUT = pd.Timestamp("2018-01-01")
SPREAD_LEG, SWAP_LEG = 0.0007, 0.0002


def rv_strategy(sig_series, h):
    """position in the spread (long BNO short USO = +1), entered at close, held h days, non-overlapping trades"""
    s = sig_series.values
    pos = np.zeros(len(s))
    i = 0
    while i < len(s) - 1:
        if np.isfinite(s[i]) and s[i] != 0:
            pos[i + 1:i + 1 + h] = s[i]
            i += h
        else:
            i += 1
    pos = pd.Series(pos, index=sig_series.index)
    prev = pos.shift(1).fillna(0)
    cost = (pos - prev).abs() * SPREAD_LEG + pos.abs() * 2 * SWAP_LEG          # 2 legs: spread per leg per side ~ 0.07%/2*2
    return pos * spread_ret - cost, pos


variants = {}
for look in (20, 60):
    z = (lr - lr.rolling(look).mean()) / lr.rolling(look).std()
    sig = pd.Series(np.where(z > 1.5, -1, np.where(z < -1.5, 1, 0)), index=z.index).where(z.notna())
    for h in (5, 10, 20):
        variants[f"z{look}_h{h}"] = (sig, h)


def evaluate(sig_shift=0):
    out = {}
    for k, (sig, h) in variants.items():
        s = sig if sig_shift == 0 else pd.Series(np.roll(sig.values, sig_shift), index=sig.index)
        x, pos = rv_strategy(s, h)
        a, b = x[x.index < CUT].dropna(), x[x.index >= CUT].dropna()
        out[k] = (tt(a), tt(b), b.mean() * 252, (pos[pos.index >= CUT] != 0).mean())
    return out


real = evaluate()
null_best = np.array([max(v[1] for v in evaluate(int(o)).values()) for o in rng.integers(250, len(px) - 250, 400)])
res["brent_wti_rv"] = {k: dict(IS_t=round(v[0], 2), OOS_t=round(v[1], 2), OOS_ann_return=round(float(v[2]), 4),
                               OOS_time_in_market=round(float(v[3]), 2),
                               p_family=round(float((null_best >= v[1]).mean()), 3)) for k, v in real.items()}
res["brent_wti_daily_relative_vol_pct"] = round(float(spread_ret.std() * 100), 3)

# 3) swap-free value for the carry strategy -------------------------------------------------------
eia = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
c = uso.Close
r = c.pct_change()
back = (eia.RCLC1 - eia.RCLC2).reindex(c.index).ffill(limit=5)
sig = (back > 0).astype(float).where(back.notna()).shift(1)
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
df = pd.DataFrame({"r": r, "sig": sig, "rv": rv}).loc["2006-05-01":eia.RCLC1.dropna().index[-1]].dropna()
pos = df.sig * np.minimum(2.0, 0.25 / df.rv)
prev = pos.shift(1).fillna(0)
for name, swap in (("with_swap_0.02pct_day", 0.0002), ("swap_free", 0.0)):
    x = pos * df.r - (pos - prev).abs() * 0.00035 - pos.abs() * swap
    o = x[x.index >= "2016-01-01"]
    res[f"carry_{name}"] = dict(OOS_ann_return=round(float(o.mean() * 252), 4),
                                OOS_sharpe=round(float(o.mean() / o.std() * np.sqrt(252)), 2),
                                full_ann_return=round(float(x.mean() * 252), 4),
                                full_sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2))

json.dump(res, open(os.path.join(OUT, "relative_and_costs.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
