"""$31 -> $10,000 in 3 months: what does mathematics allow?

1) Law (optional stopping theorem): in any game with no edge, whatever the
   strategy, P(reach target before losing everything) <= start / target.
   With trading costs (a negative edge) it is lower.
2) The fastest possible route is 'bold play': put the whole account at risk on
   each trade with a stop of 1 ATR and a target of k ATR, and hope for a winning
   streak. We measure, on real WTI history, how often a k-ATR target is hit before
   a 1-ATR stop, and how long it takes, then compute the chance of the streak.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from lib import load, atr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
START, TARGET, DAYS = 31.0, 10_000.0, 63          # ~3 months of trading days
COST_ATR = 0.05 / 4.5                               # spread in ATR units at today's ATR (~$4.5)

df = load(os.path.join(ROOT, "data/CLF_1d.csv"))
df = df[~((df.index >= "2020-03-15") & (df.index <= "2020-06-15"))]
a = atr(df, 20).values
O, H, L = df.Open.values, df.High.values, df.Low.values
rng = np.random.default_rng(3)

out = {"law_max_probability_no_edge": START / TARGET}
rows = []
for k in [1, 2, 3, 5, 10]:
    wins, durs, n = 0, [], 0
    for i in rng.integers(250, len(df) - 300, 6000):
        if not np.isfinite(a[i - 1]):
            continue
        d = rng.choice([-1, 1])
        e = O[i]
        stop, tgt = e - d * a[i - 1], e + d * k * a[i - 1]
        res = None
        for j in range(i, min(len(df), i + 250)):
            hit_s = L[j] <= stop if d == 1 else H[j] >= stop
            hit_t = H[j] >= tgt if d == 1 else L[j] <= tgt
            if hit_s:                    # stop first on ties (worst case)
                res = 0; break
            if hit_t:
                res = 1; break
        if res is None:
            continue
        n += 1; wins += res; durs.append(j - i + 1)
    p = wins / n
    mult = 1 + k * (1 - COST_ATR) - COST_ATR      # account multiplier on a win (all-in, after costs)
    need = math.ceil(math.log(TARGET / START) / math.log(mult))
    days = need * float(np.mean(durs))
    rows.append(dict(target_ATR=k, win_rate=round(p, 4), fair_win_rate=round(1 / (1 + k), 4),
                     wins_in_a_row_needed=need, avg_days_per_trade=round(float(np.mean(durs)), 1),
                     days_needed=round(days, 0), fits_in_3_months=days <= DAYS,
                     probability=p ** need))
out["bold_play"] = rows
json.dump(out, open(os.path.join(OUT, "three_months.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
