"""Final exam on markets never used for design or selection: heating oil (HO)
and gasoline (RB). The candidate list below was frozen BEFORE running this file."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, trade_stats  # noqa: E402
from rules import blocks, simulate, score  # noqa: E402
import strategies_daily as sd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")

CANDIDATE_RULES = [   # (conditions, direction, hold) - frozen from rule_miner themes
    (("CLOSE_BOT20", "NEW20HI"), 1, 1),
    (("RSI14<30", "UPDAY"), -1, 1),
    (("WED", "GAP_UP"), 1, 2),
    (("MON", "3UP"), -1, 1),
    (("RSI2<10", "ER>0.3", "CLOSE_BOT20"), 1, 1),
]
CANDIDATE_TREND = [dict(N=20, M=10, k=2.0), dict(N=55, M=20, k=2.0), dict(N=100, M=50, k=2.0),
                   dict(N=55, M=10, k=2.0)]

rows = []
for mkt, path in [("HEATING_OIL", "data/HOF_1d.csv"), ("GASOLINE", "data/RBF_1d.csv")]:
    df = load(os.path.join(ROOT, path))
    # same cost as oil, in proportion to price ($/gallon vs $/barrel)
    c = Costs().scaled(df.Close.median() / load(os.path.join(ROOT, "data/CLF_1d.csv")).Close.median())
    names, M, a = blocks(df)
    O = df.Open.values
    for conds, d, hold in CANDIDATE_RULES:
        sig = M[:, [names.index(x) for x in conds]].all(axis=1)
        R = simulate(sig, d, hold, O, a, 200, len(O), c=c)
        rows.append(dict(market=mkt, strategy=" AND ".join(conds) + f" -> {'BUY' if d == 1 else 'SELL'} {hold}d",
                         n=len(R), win=(R > 0).mean(), avgR=R.mean(), tstat=score(R, 5)))
    for p in CANDIDATE_TREND:
        tr = sd.donchian(df, costs=c, **p)
        st = trade_stats(tr)
        rows.append(dict(market=mkt, strategy=f"DONCHIAN {p['N']}/{p['M']} k{p['k']}", n=st["n"],
                         win=st["win"], avgR=st["avgR"], tstat=st["tstat"]))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "holdout_ho_rb.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
