"""Test the original ideas (inventions.py) + an ensemble breakout.
Same split as the daily study: IS < 2016 <= OOS."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, trade_stats, split  # noqa: E402
import inventions as inv  # noqa: E402
import strategies_daily as sd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
CUT = "2016-01-01"
markets = {"WTI": (load(os.path.join(ROOT, "data/CLF_1d.csv")), sd.WTI_BLACKOUT),
           "BRENT": (load(os.path.join(ROOT, "data/BZF_1d.csv")), None)}

grid = []
for hi, lo in [(0.30, 0.15), (0.35, 0.20), (0.40, 0.20)]:
    grid.append(("A_REGIME_SWITCH", dict(hi=hi, lo=lo), inv.regime_switch))
for x in [0.3, 0.6, 1.0]:
    for mode in ["fade", "go"]:
        for hold in [1, 3]:
            grid.append(("B_WEEKEND_GAP", dict(x=x, mode=mode, hold=hold), inv.weekend_gap))
for var in ["nr7", "nr7_inside", "box"]:
    for ex in ["time", "trail"]:
        grid.append(("C_COIL", dict(variant=var, exit_mode=ex), inv.coil))
for x in [0.5, 1.0]:
    for mode in ["go", "fade"]:
        grid.append(("D_POST_EIA", dict(x=x, mode=mode), inv.post_eia))
for zt in [2.0, 2.5, 3.0]:
    grid.append(("E_RUBBER_BAND", dict(zt=zt), inv.rubber_band))
for th in [10, 20]:
    for ex in ["2R", "mom"]:
        grid.append(("F_TREND_DIP", dict(rsi_th=th, exit_mode=ex), inv.trend_dip))

rows, store = [], {}
for mkt, (df, black) in markets.items():
    for fam, params, fn in grid:
        tr = fn(df, costs=Costs(), blackout=black, **params)
        tr2 = fn(df, costs=Costs().scaled(2), blackout=black, **params)
        is_, oos = split(tr, CUT)
        _, oos2 = split(tr2, CUT)
        row = dict(market=mkt, family=fam, params=json.dumps(params))
        for tag, t in (("IS", is_), ("OOS", oos), ("OOSx2cost", oos2), ("ALL", tr)):
            for k_, v in trade_stats(t).items():
                row[f"{tag}_{k_}"] = v
        rows.append(row)
        store[(mkt, fam, json.dumps(params))] = tr

    # G: ensemble breakout = three Donchian systems at 1/3 risk each
    parts = [sd.donchian(df, N=N, M=M, k=2.0, blackout=black) for N, M in [(20, 10), (55, 20), (100, 50)]]
    store[(mkt, "G_ENSEMBLE_BREAKOUT", "20/10+55/20+100/50")] = parts

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "inventions_grid.csv"), index=False)
pd.to_pickle(store, os.path.join(OUT, "inventions_trades.pkl"))
pd.set_option("display.width", 250)
cols = ["market", "family", "params", "IS_n", "IS_avgR", "IS_tstat", "OOS_n", "OOS_win", "OOS_avgR",
        "OOS_pf", "OOS_tstat", "OOSx2cost_avgR", "ALL_tstat"]
print(res[cols].round(3).to_string(index=False))
