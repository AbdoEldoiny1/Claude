"""Strategy generator: random search + genetic evolution of rule combinations.

A strategy = AND of 2-3 conditions (from 50 building blocks) + direction + hold days.
Fitness is measured on WTI 2000-2015 only. The survivors are then judged on
WTI 2016-2026 (unseen years) and on Brent (an unseen market).
This shows whether a machine can 'invent' an edge or just memorises noise.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, atr, rsi  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
rng = np.random.default_rng(42)
costs = Costs()


from rules import blocks, simulate, score  # noqa: E402


def random_strategy(nb):
    k = rng.integers(2, 4)
    return dict(conds=tuple(sorted(rng.choice(nb, size=k, replace=False))),
                d=int(rng.choice([-1, 1])), hold=int(rng.choice([1, 2, 3, 5, 10])))


def mutate(s, nb):
    s = dict(conds=list(s["conds"]), d=s["d"], hold=s["hold"])
    r = rng.random()
    if r < 0.5:
        s["conds"][rng.integers(len(s["conds"]))] = int(rng.integers(nb))
    elif r < 0.7:
        s["hold"] = int(rng.choice([1, 2, 3, 5, 10]))
    elif r < 0.8:
        s["d"] *= -1
    elif len(s["conds"]) < 3:
        s["conds"].append(int(rng.integers(nb)))
    else:
        s["conds"].pop(int(rng.integers(len(s["conds"]))))
    s["conds"] = tuple(sorted(set(s["conds"])))
    if len(s["conds"]) < 2:
        s["conds"] = tuple(sorted(set(s["conds"]) | {int(rng.integers(nb))}))
    return s


wti = load(os.path.join(ROOT, "data/CLF_1d.csv"))
wti = wti[~((wti.index >= "2020-03-15") & (wti.index <= "2020-06-15"))]
brent = load(os.path.join(ROOT, "data/BZF_1d.csv"))
names, Mw, aw = blocks(wti)
_, Mb, ab = blocks(brent)
Ow, Ob = wti.Open.values, brent.Open.values
cut = int(np.searchsorted(wti.index.values, np.datetime64("2016-01-01")))
nb = len(names)


def evaluate(s, which="IS"):
    if which in ("IS", "OOS"):
        sig = Mw[:, list(s["conds"])].all(axis=1)
        st, en = (200, cut) if which == "IS" else (cut, len(Ow))
        return simulate(sig, s["d"], s["hold"], Ow, aw, st, en)
    sig = Mb[:, list(s["conds"])].all(axis=1)
    return simulate(sig, s["d"], s["hold"], Ob, ab, 200, len(Ob))


def label(s):
    return " AND ".join(names[c] for c in s["conds"]) + f" -> {'BUY' if s['d'] == 1 else 'SELL'} hold {s['hold']}d"


# 1) random search
pop = [random_strategy(nb) for _ in range(4000)]
fit = [score(evaluate(s)) for s in pop]
print("random strategies tested:", len(pop), " with IS t>2:", sum(f > 2 for f in fit),
      f" (expected by pure luck ~{0.023 * sum(f > -9 for f in fit):.0f})")

# 2) genetic evolution on IS fitness
order = np.argsort(fit)[::-1]
elite = [pop[i] for i in order[:200]]
for gen in range(25):
    kids = [mutate(elite[rng.integers(len(elite))], nb) for _ in range(400)]
    allp = elite + kids
    f2 = [score(evaluate(s)) for s in allp]
    o2 = np.argsort(f2)[::-1]
    seen, elite = set(), []
    for i in o2:
        key = (allp[i]["conds"], allp[i]["d"], allp[i]["hold"])
        if key not in seen:
            seen.add(key); elite.append(allp[i])
        if len(elite) == 200:
            break
    if gen % 5 == 4:
        print(f"generation {gen + 1}: best IS t-stat = {max(f2):.2f}", flush=True)

rows = []
for s in elite[:30]:
    Ri, Ro, Rb = evaluate(s, "IS"), evaluate(s, "OOS"), evaluate(s, "BRENT")
    rows.append(dict(rule=label(s), IS_n=len(Ri), IS_avgR=Ri.mean(), IS_t=score(Ri, 1),
                     OOS_n=len(Ro), OOS_avgR=Ro.mean() if len(Ro) else np.nan, OOS_t=score(Ro, 5),
                     BRENT_n=len(Rb), BRENT_avgR=Rb.mean() if len(Rb) else np.nan, BRENT_t=score(Rb, 5)))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "rule_miner_top30.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print(res.round(3).to_string(index=False))
print("\nmean IS t of top-30:", res.IS_t.mean().round(2), "| mean OOS t:", res.OOS_t.mean().round(2),
      "| OOS positive:", (res.OOS_avgR > 0).sum(), "/ 30", "| Brent positive:", (res.BRENT_avgR > 0).sum(), "/ 30")
# scatter data for the report: IS vs OOS on a random sample of the first search
samp = [pop[i] for i in rng.choice(len(pop), 600, replace=False)]
sc = pd.DataFrame([dict(IS_t=score(evaluate(s, "IS")), OOS_t=score(evaluate(s, "OOS"), 10)) for s in samp])
sc = sc[(sc.IS_t > -9) & (sc.OOS_t > -9)]
sc.to_csv(os.path.join(OUT, "rule_miner_is_vs_oos.csv"), index=False)
print("correlation IS t vs OOS t over random strategies:", round(sc.corr().iloc[0, 1], 3), "n=", len(sc))
