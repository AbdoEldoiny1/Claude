"""Run the hourly strategies on WTI and Brent (Jul-2024 .. today).
IS  : before 2025-10-01   OOS : from 2025-10-01
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, trade_stats, split  # noqa: E402
import strategies_hourly as sh  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
CUT = "2025-10-01"
TZ = "America/New_York"

markets = {"WTI": load(os.path.join(ROOT, "data/CLF_1h.csv"), tz=TZ),
           "BRENT": load(os.path.join(ROOT, "data/BZF_1h.csv"), tz=TZ)}

grid = []
for tp in [1.5, 2.0, 3.0]:
    grid.append(("PULLBACK_EMA (my earlier advice)", dict(tp_R=tp), sh.pullback_ema))
for sm in ["opposite", "mid"]:
    for ex in [11, 14]:
        grid.append(("ORB_NY_9am", dict(start_hour=9, exit_hour=ex, stop_mode=sm), sh.orb))
    grid.append(("ORB_NY_9am_tp2", dict(start_hour=9, exit_hour=14, stop_mode=sm, tp_R=2.0), sh.orb))
for sm in ["opposite", "mid"]:
    grid.append(("ORB_LONDON_3am", dict(start_hour=3, exit_hour=11, stop_mode=sm), sh.orb))
for mode in ["momentum", "reversal"]:
    for hold in [12, 14]:
        grid.append(("EIA_WED", dict(mode=mode, hold_to=hold), sh.eia_wednesday))
for N, M in [(24, 12), (48, 24), (120, 48)]:
    for k in [2.0, 3.0]:
        grid.append(("DONCHIAN_H1", dict(N=N, M=M, k=k), sh.donchian_h))

rows, store = [], {}
for mkt, df in markets.items():
    for fam, params, fn in grid:
        tr = fn(df, costs=Costs(), **params)
        tr2 = fn(df, costs=Costs().scaled(2), **params)
        is_, oos = split(tr, CUT)
        _, oos2 = split(tr2, CUT)
        row = dict(market=mkt, family=fam, params=json.dumps(params))
        for tag, t in (("IS", is_), ("OOS", oos), ("OOSx2cost", oos2), ("ALL", tr)):
            for k_, v in trade_stats(t).items():
                row[f"{tag}_{k_}"] = v
        rows.append(row)
        store[(mkt, fam, json.dumps(params))] = tr

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "hourly_grid.csv"), index=False)
pd.to_pickle(store, os.path.join(OUT, "hourly_trades.pkl"))

pd.set_option("display.width", 260)
cols = ["market", "family", "params", "IS_n", "IS_avgR", "IS_tstat", "OOS_n", "OOS_win",
        "OOS_avgR", "OOS_pf", "OOS_tstat", "OOSx2cost_avgR", "ALL_tstat"]
print(res[cols].round(3).to_string(index=False))

print("\n=== Hour-of-day drift (WTI, $/bbl per hour) ===")
t = sh.hour_of_day_table(markets["WTI"], pd.Timestamp(CUT, tz=TZ))
print(t[["mean_IS", "t_IS", "mean_OOS", "t_OOS"]].round(3).to_string())
t.to_csv(os.path.join(OUT, "hour_of_day_wti.csv"))
