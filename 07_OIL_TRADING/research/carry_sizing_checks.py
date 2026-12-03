"""Three checks on how the carry rule reads and sizes its signal. None of them changed the strategy.

1) Volatility estimate: the strategy sizes by the last 20 days' realized volatility of USO. OVX (the market's implied
   volatility for USO options, known at yesterday's close) looks forward instead. Same 25% target, same rule and costs.
2) Signal strength: is a deeper backwardation worth a bigger position? Next-day return of the rolled WTI front future
   (EIA settlements; on the day contract 1 changes, the new contract against its own previous settlement) grouped by
   yesterday's log(C1/C2): contango, 0-0.5%, 0.5-1%, 1-2%, over 2%. 1986-2005 is the period the rule was chosen on.
3) Which pair of contracts: the rule reads contract 1 vs 2. The same rule on 2 vs 3, 1 vs 3 and 3 vs 4 (a robustness
   check; signal_today.py reads 2 vs 3 in the last 5 business days before contract 1 expires, when the CFD already holds 2).
    python3 carry_sizing_checks.py [output.json]     (default results/carry_sizing_checks.json)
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
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "carry_sizing_checks.json")
HALF_SPREAD, SWAP_DAY, TARGET = 0.00035, 0.0002, 0.25

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
r = uso.Close.pct_change()
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
ovx = pd.read_csv(os.path.join(DATA, "OVX_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index().Close
ovx = (ovx.reindex(r.index).ffill(limit=3) / 100).shift(1)
eia = pd.read_csv(os.path.join(DATA, "eia", "eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
with np.errstate(invalid="ignore"):
    sp = (np.log(eia.RCLC1 / eia.RCLC2) * 100).reindex(r.index).ffill(limit=5)
sig = (sp > 0).astype(float).where(sp.notna()).shift(1)


def run(s, vol):
    pos = (s * np.minimum(2.0, TARGET / vol.clip(lower=1e-6))).fillna(0.0)
    return pos * r - (pos - pos.shift(1).fillna(0)).abs() * HALF_SPREAD - pos.abs() * SWAP_DAY


def stats(x):
    x = x.dropna()
    eq = (1 + x).cumprod()
    return dict(sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2), ann_return=round(float(x.mean() * 252), 4),
                ann_vol=round(float(x.std() * np.sqrt(252)), 3), maxdd=round(float((eq / eq.cummax() - 1).min()), 3))


res = {"sizing": {}}
for a, b in (("2007-06-01", "2015-12-31"), ("2016-01-01", "2024-04-05")):
    res["sizing"][f"{a[:4]}_{b[:4]}"] = {k: stats(run(sig, v).loc[a:b]) for k, v in
                                         (("realized_20d (used)", rv), ("OVX_implied", ovx), ("average_of_both", (rv + ovx) / 2))}

cv = eia[["RCLC1", "RCLC2"]].dropna()
cv = cv[(cv > 0).all(axis=1)]
hol = nymex_holidays("1983-01-01", "2025-01-01").index
bd = pd.bdate_range("1983-01-01", "2025-01-01")
bd = bd[~bd.isin(hol)]
sw = []
for p in pd.period_range("1986-01", "2024-04", freq="M"):
    d25 = pd.Timestamp(p.year, p.month, 25)
    prior = bd[bd < d25]
    sw.append(bd[bd.get_loc(prior[-3] if d25 in bd else prior[-4]) + 1])
rolled = cv.RCLC1.pct_change()
m = cv.index.isin(pd.DatetimeIndex(sw))
rolled[m] = (cv.RCLC1 / cv.RCLC2.shift(1) - 1)[m]
s1 = np.log(cv.RCLC1 / cv.RCLC2).shift(1) * 100
bins, lab = [-np.inf, 0, 0.5, 1, 2, np.inf], ["contango", "0_to_0.5pct", "0.5_to_1pct", "1_to_2pct", "over_2pct"]
res["by_backwardation_depth"] = {}
for a, b in (("1986-01-01", "2005-12-31"), ("2006-01-01", "2015-12-31"), ("2016-01-01", "2024-04-05")):
    x = pd.DataFrame({"ret": rolled, "s": s1}).loc[a:b].dropna()
    res["by_backwardation_depth"][f"{a[:4]}_{b[:4]}"] = {
        str(k): dict(days=int(len(g)), ann_return_pct=round(float(g.mean() * 252 * 100), 1), t=round(float(g.mean() / g.std() * np.sqrt(len(g))), 2))
        for k, g in x.groupby(pd.cut(x.s, bins, labels=lab), observed=True).ret}
ok = eia[["RCLC1", "RCLC2", "RCLC3", "RCLC4"]].notna().all(axis=1)
pairs = {"C1_over_C2 (used)": eia.RCLC1 > eia.RCLC2, "C2_over_C3": eia.RCLC2 > eia.RCLC3, "C1_over_C3": eia.RCLC1 > eia.RCLC3,
         "C3_over_C4": eia.RCLC3 > eia.RCLC4}
res["contract_pair"], base = {}, None
for k, v in pairs.items():
    s = v.astype(float).where(ok).reindex(r.index).ffill(limit=5).shift(1)
    base = s if base is None else base
    x, P = run(s, rv), slice("2006-05-01", "2024-04-05")
    res["contract_pair"][k] = dict(sharpe_2006_2015=stats(x.loc["2006-05-01":"2015-12-31"])["sharpe"], sharpe_2016_2024=stats(x.loc["2016-01-01":"2024-04-05"])["sharpe"],
                                   long_share=round(float(s.loc[P].mean()), 2), same_position_as_used_rule=round(float((s.loc[P] == base.loc[P]).mean()), 2))
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
print(json.dumps(res, indent=1))
