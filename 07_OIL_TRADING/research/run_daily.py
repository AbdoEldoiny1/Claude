"""Run every daily strategy over a parameter grid on WTI and Brent.

In-sample (IS)  : start .. 2015-12-31  -> parameters are chosen here only
Out-of-sample   : 2016-01-01 .. today  -> the honest test
"""
import itertools
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, trade_stats, split  # noqa: E402
import strategies_daily as sd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
CUT = "2016-01-01"

markets = {
    "WTI": (load(os.path.join(ROOT, "data/CLF_1d.csv")), sd.WTI_BLACKOUT),
    "BRENT": (load(os.path.join(ROOT, "data/BZF_1d.csv")), None),
}

grid = []
for N, M, k in itertools.product([20, 55, 100], [10, 20, 50], [2.0, 3.0]):
    if M < N:
        grid.append(("DONCHIAN", dict(N=N, M=M, k=k), sd.donchian))
        grid.append(("DONCHIAN_MA200", dict(N=N, M=M, k=k, trend_ma=200), sd.donchian))
for fast, slow in [(10, 50), (20, 100), (50, 200)]:
    for k in [2.0, 3.0, 4.0]:
        grid.append(("EMA_CROSS", dict(fast=fast, slow=slow, k=k), sd.ema_cross))
for L in [60, 120, 250]:
    grid.append(("TSMOM", dict(L=L), sd.tsmom))
    grid.append(("TSMOM_STOP3", dict(L=L, stop_k=3.0), sd.tsmom))
for lo, k in itertools.product([5, 10, 20], [2.0, 3.0]):
    grid.append(("RSI2_MR", dict(lo=lo, k=k), sd.rsi2_mr))

rows = []
trades_store = {}
for mkt, (df, black) in markets.items():
    for fam, params, fn in grid:
        tr = fn(df, costs=Costs(), blackout=black, **params)
        tr2 = fn(df, costs=Costs().scaled(2), blackout=black, **params)
        is_, oos = split(tr, CUT)
        _, oos2 = split(tr2, CUT)
        row = dict(market=mkt, family=fam, params=json.dumps(params))
        for tag, t in (("IS", is_), ("OOS", oos), ("OOSx2cost", oos2), ("ALL", tr)):
            st = trade_stats(t)
            for k_, v in st.items():
                row[f"{tag}_{k_}"] = v
        rows.append(row)
        trades_store[(mkt, fam, json.dumps(params))] = tr

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "daily_grid.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
cols = ["market", "family", "params", "IS_n", "IS_avgR", "IS_tstat", "OOS_n", "OOS_win",
        "OOS_avgR", "OOS_pf", "OOS_tstat", "OOSx2cost_avgR", "OOS_maxdd_1pct"]

print("\n=== Family robustness: share of parameter sets with positive OOS expectancy ===")
fam = res.groupby(["market", "family"]).agg(
    sets=("OOS_avgR", "size"),
    pos_IS=("IS_avgR", lambda s: (s > 0).mean()),
    pos_OOS=("OOS_avgR", lambda s: (s > 0).mean()),
    med_OOS_avgR=("OOS_avgR", "median"),
    med_OOS_pf=("OOS_pf", "median"))
print(fam.round(3))

print("\n=== Parameter set picked on IS only (best IS t-stat), then judged OOS ===")
pick = res.loc[res.groupby(["market", "family"])["IS_tstat"].idxmax()]
print(pick[cols].round(3).to_string(index=False))

print("\n=== Top 15 by OOS t-stat (for reference only - this is hindsight) ===")
print(res.sort_values("OOS_tstat", ascending=False)[cols].head(15).round(3).to_string(index=False))

pd.to_pickle(trades_store, os.path.join(OUT, "daily_trades.pkl"))
