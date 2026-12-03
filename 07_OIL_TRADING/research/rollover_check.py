"""How much of the carry strategy depends on the broker passing the futures roll through to the CFD?

A CFD on oil follows the front futures contract. When that contract expires the CFD jumps to the next one.
In backwardation the next contract is cheaper, so the CFD price drops on roll day without any real move.
  - Broker A (rollover adjustment, e.g. XTB, Plus500, Interactive Brokers): a long is credited the gap -> it earns
    exactly what a rolled futures position earns (what all our backtests assume, USO / EIA rolled).
  - Broker B (no adjustment, flat swap only): a long eats every roll gap.
This script runs the carry rule (long in backwardation, 1x, same costs) both ways, 1986-2024 (EIA curve).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fundamentals.py")
ns = {"__file__": src_path}
exec(compile(open(src_path, encoding="utf-8").read().split("# weekly entries")[0], src_path, "exec"), ns)
cv, r_roll, roll = ns["cv"], ns["r1"], ns["roll"]
r_gap = cv.C1.pct_change()                                  # front-month price with the roll gaps left in
sig = (cv.C1 > cv.C2).astype(float).shift(1)                # yesterday's curve
black = (cv.index >= "2020-03-15") & (cv.index <= "2020-06-15")
HALF, SWAP = 0.00035, 0.0002


def strat(r):
    pos = sig.fillna(0).values
    prev = np.r_[0.0, pos[:-1]]
    x = pd.Series(pos * r.values - np.abs(pos - prev) * HALF - pos * SWAP, index=r.index)
    return x[~black].dropna()


res = {}
for name, r in (("broker_passes_roll_through", r_roll), ("broker_ignores_roll_gap", r_gap)):
    x = strat(r)
    for per, part in (("1986_2005", x[x.index < "2006"]), ("2006_2024", x[x.index >= "2006"])):
        res[f"{name}_{per}"] = dict(ann_return=round(float(part.mean() * 252), 4),
                                    sharpe=round(float(part.mean() / part.std() * np.sqrt(252)), 2))
g = (r_gap - r_roll)[roll & ~black]
gb = g[sig[roll & ~black] == 1]
res["avg_roll_gap_when_long_pct"] = round(float(gb.mean() * 100), 3)
res["roll_gaps_per_year"] = 12
res["yearly_drag_if_ignored_pct"] = round(float(gb.mean() * 100 * 12 * (sig == 1).mean()), 2)
json.dump(res, open(os.path.join(ROOT, "results", "rollover_check.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
