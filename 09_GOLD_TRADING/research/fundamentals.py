"""Does anything outside gold's own price tell where gold goes next? Real rates, the dollar, positioning, silver, fear.

Gold moves WITH real yields and the dollar on the same day (well known); the question here is only what a trader can
use: a reading known before the position is taken. Every reading below is lagged so it is known at the GLD close
(16:00 New York) where the position starts:
  real_yield_change_20d   change of the 10-year TIPS yield (FRED DFII10) over 20 days, as of the day before
  real_yield_vs_1y        DFII10 minus its own 250-day average, as of the day before
  dollar_change_20d       change of the broad dollar index (FRED DTWEXBGS) over 20 days, as of the day before
  breakeven_change_20d    change of the 10-year breakeven inflation rate (FRED T10YIE), as of the day before
  mm_net_z3y              managed money net long / open interest (CFTC disaggregated, COMEX gold), z-score against
                          its own 3 years; a report (positions on Tuesday, out Friday 15:30) is used from the Monday
                          after, so it is two sessions old at least
  gold_silver_z1y         log(GC=F / SI=F) against its own 250-day average and spread, as of the day before
  vix_z1y                 VIX against its own 250 days, as of the day before
  miners_vs_gold_20d      GDX return minus GLD return over 20 days, as of the day before
For each: the forward return of gold over the next 5 and 20 sessions by thirds of the reading (low, middle, high),
in 2006-2014 and 2015-2026 (thirds cut in each half on its own); the gap high-minus-low with a t from
non-overlapping blocks; and a rule "long gold when the reading is on gold's good side, flat otherwise" (the side
fixed from 2006-2014, judged on 2015-2026) against buy-and-hold, with the costs of strategies_daily.py (no swap).
    python3 -I fundamentals.py [output.json]      (default results/fundamentals.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import DATA, OUT, gld, perf, r3, yahoo  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "fundamentals.json")
HALF_SPREAD = 0.00005
g = gld().Close
idx = g.index
lr = np.log(g).diff()
fred = pd.read_csv(os.path.join(DATA, "fred_daily.csv"), index_col=0, parse_dates=True)
fr = fred.reindex(idx.union(fred.index)).ffill(limit=5).reindex(idx)


def known_at_monday(weekly, days):
    """Value of the latest report usable at each day: report date (Tuesday) + 6 days = the Monday after."""
    w = weekly.dropna()
    w.index = w.index + pd.Timedelta(days=6)
    return w.reindex(w.index.union(days)).ffill(limit=None).reindex(days)


def z(s, n=250, min_n=120):
    return (s - s.rolling(n, min_periods=min_n).mean()) / s.rolling(n, min_periods=min_n).std()


sig = {}
sig["real_yield_change_20d"] = (fr.DFII10 - fr.DFII10.shift(20)).shift(1)
sig["real_yield_vs_1y"] = (fr.DFII10 - fr.DFII10.rolling(250, min_periods=120).mean()).shift(1)
sig["dollar_change_20d"] = np.log(fr.DTWEXBGS / fr.DTWEXBGS.shift(20)).shift(1)
sig["breakeven_change_20d"] = (fr.T10YIE - fr.T10YIE.shift(20)).shift(1)
cot = pd.read_csv(os.path.join(DATA, "cot_disagg_gold.csv"), parse_dates=["report_date"]).set_index("report_date").sort_index()
net = (cot.mm_long - cot.mm_short) / cot.oi
netz = (net - net.rolling(156, min_periods=52).mean()) / net.rolling(156, min_periods=52).std()
sig["mm_net_z3y"] = known_at_monday(netz, idx)
gc, si = yahoo("GCF").Close, yahoo("SIF").Close
gs = np.log(gc / si).reindex(idx).ffill(limit=3)
sig["gold_silver_z1y"] = z(gs).shift(1)
vix = yahoo("VIX").Close.reindex(idx).ffill(limit=3)
sig["vix_z1y"] = z(vix).shift(1)
gdx = yahoo("GDX").Close.reindex(idx).ffill(limit=3)
sig["miners_vs_gold_20d"] = (np.log(gdx / gdx.shift(20)) - np.log(g / g.shift(20))).shift(1)

fwd = {h: lr.rolling(h).sum().shift(-h) for h in (5, 20)}      # return from today's close over the next h sessions
HALVES = (("y2006_2014", "2006-07-01", "2014-12-31"), ("y2015_2026", "2015-01-01", "2026-12-31"))


def thirds(s, f, h):
    d = pd.concat([s.rename("s"), f.rename("f")], axis=1, sort=True).dropna()
    if len(d) < 300:
        return None
    q = d.s.quantile([1 / 3, 2 / 3]).values
    lo, mid, hi = d.f[d.s <= q[0]], d.f[(d.s > q[0]) & (d.s <= q[1])], d.f[d.s > q[1]]
    # non-overlapping blocks: every h-th day
    dd = d.iloc[::h]
    qq = dd.s.quantile([1 / 3, 2 / 3]).values
    a, b = dd.f[dd.s > qq[1]], dd.f[dd.s <= qq[0]]
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return dict(low_mean_pct=r3(lo.mean() * 100), mid_mean_pct=r3(mid.mean() * 100), high_mean_pct=r3(hi.mean() * 100),
                high_minus_low_pct=r3((hi.mean() - lo.mean()) * 100), t_non_overlapping=r3(t), days=int(len(d)))


def rule_perf(pos, a, b):
    pos = pos.fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    cost = pos.diff().abs().fillna(0.0) * HALF_SPREAD
    x = (held * g.pct_change().fillna(0.0) - cost.shift(1).fillna(0.0)).loc[a:b]
    p = perf(x)
    p["time_in_market"] = r3(held.loc[a:b].mean())
    return p


res = {"data": f"GLD {idx[0].date()} .. {idx[-1].date()}", "buy_and_hold": {k: rule_perf(pd.Series(1.0, index=idx), a, b) for k, a, b in HALVES}}
for name, s in sig.items():
    out = {"first_value": str(s.dropna().index[0].date()) if s.notna().any() else None}
    for h in (5, 20):
        out[f"forward_{h}d_by_thirds"] = {k: thirds(s.loc[a:b], fwd[h].loc[a:b], h) for k, a, b in HALVES}
    # gold's good side from 2006-2014 (5-day thirds): high or low third better?
    t1 = out["forward_5d_by_thirds"]["y2006_2014"]
    if t1:
        good_high = t1["high_mean_pct"] > t1["low_mean_pct"]
        med = s.loc["2006-07-01":"2014-12-31"].median()
        pos = ((s > med) if good_high else (s < med)).astype(float).where(s.notna(), 1.0)
        out["rule"] = dict(long_when=("above" if good_high else "below") + f" the 2006-2014 median {r3(med)}",
                           **{k: rule_perf(pos, a, b) for k, a, b in HALVES})
    res[name] = out
res["reading"] = (
    "Nothing here tells where gold goes next in both halves. The best-looking ones turn around: the change of "
    "breakeven inflation (gold better after it rose, t 2.0 on 5 days in 2006-2014; the other way in 2015-2026), the "
    "gold/silver ratio (nothing in 2006-2014; t 2.0 on 20 days in 2015-2026). Real yields, the dollar, managed-money "
    "positioning, VIX and the miners: |t| under 1.1 in both halves. Every rule built on them earns less than holding "
    "gold after 2014. Gold moves with real rates and the dollar on the same day; it cannot be timed with them.")
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
