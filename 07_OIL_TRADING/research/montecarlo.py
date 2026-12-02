"""The honest math: can $31 become $10,000?

1) Build the best system the research found (two short-term reversal rules on
   WTI + Brent, plus the Brent breakout ensemble) using ONLY out-of-sample trades
   (2016+), i.e. results the selection process never saw.
2) Bootstrap those trades into thousands of possible futures, at different risk
   per trade, and count how often the account reaches $10,000 vs. gets wiped out.
3) Same with monthly deposits, to show what actually moves the needle.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import load, trade_stats  # noqa: E402
from rules import blocks, simulate  # noqa: E402
import strategies_daily as sd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
rng = np.random.default_rng(7)

RULES = {"FAILED_HIGH_BUY": (("CLOSE_BOT20", "NEW20HI"), 1, 1),
         "DEAD_CAT_SELL": (("RSI14<30", "UPDAY"), -1, 1)}

summary, oos_R = {}, []
years_oos = None
for mkt, path in [("WTI", "data/CLF_1d.csv"), ("BRENT", "data/BZF_1d.csv"),
                  ("HEATING_OIL", "data/HOF_1d.csv"), ("GASOLINE", "data/RBF_1d.csv")]:
    df = load(os.path.join(ROOT, path))
    if mkt == "WTI":
        df = df[~((df.index >= "2020-03-15") & (df.index <= "2020-06-15"))]
    names, M, a = blocks(df)
    from lib import Costs
    c = Costs().scaled(df.Close.median() / 60.0) if mkt in ("HEATING_OIL", "GASOLINE") else Costs()
    cut = int(np.searchsorted(df.index.values, np.datetime64("2016-01-01")))
    for rname, (conds, d, hold) in RULES.items():
        sig = M[:, [names.index(x) for x in conds]].all(axis=1)
        R_all = simulate(sig, d, hold, df.Open.values, a, 200, len(df), c=c)
        R_oos = simulate(sig, d, hold, df.Open.values, a, cut, len(df), c=c)
        summary[f"{mkt}:{rname}"] = dict(n_all=len(R_all), avgR_all=R_all.mean(),
                                         n_oos=len(R_oos), avgR_oos=R_oos.mean())
        if mkt in ("WTI", "BRENT"):
            oos_R += list(R_oos)
    if mkt == "BRENT":
        for N, M_ in [(20, 10), (55, 20), (100, 50)]:
            tr = [t for t in sd.donchian(df, N=N, M=M_, k=2.0) if t.entry_time >= pd.Timestamp("2016-01-01")]
            oos_R += [t.R / 3 for t in tr]       # each sub-system runs at 1/3 risk
        years_oos = (df.index[-1] - pd.Timestamp("2016-01-01")).days / 365.25

pd.set_option("display.width", 200)
print(pd.DataFrame(summary).T.round(3))
R = np.array(oos_R)
trades_per_year = len(R) / years_oos
print(f"\nSYSTEM (out-of-sample only): {len(R)} trades over {years_oos:.1f} years "
      f"= {trades_per_year:.1f}/yr | win {np.mean(R > 0):.2f} | avg R {R.mean():.3f} | "
      f"t {R.mean() / (R.std(ddof=1) / np.sqrt(len(R))):.2f} | Kelly f* {R.mean() / R.var():.3f}")
np.save(os.path.join(OUT, "system_oos_R.npy"), R)


def simulate_paths(R, f, years, start=31.0, target=10_000.0, ruin=3.0, deposit=0.0, n=20_000,
                   per_year=trades_per_year):
    """Bootstrap trade outcomes. Equity grows by f*R per trade; optional monthly deposit."""
    n_tr = int(round(per_year * years))
    months = int(years * 12)
    hit = np.zeros(n, bool)
    ruined = np.zeros(n, bool)
    final = np.zeros(n)
    t_hit = np.full(n, np.nan)
    draws = rng.choice(R, size=(n, n_tr), replace=True)
    trade_month = np.sort(rng.integers(0, months, size=n_tr)) if n_tr else np.array([], int)
    for p in range(n):
        e, k = start, 0
        for m in range(months):
            e += deposit
            while k < n_tr and trade_month[k] == m:
                e *= max(0.0, 1 + f * draws[p, k])
                k += 1
            if e < ruin and deposit == 0:
                ruined[p] = True
                break
            if e >= target and not hit[p]:
                hit[p] = True
                t_hit[p] = (m + 1) / 12
        final[p] = e
    return dict(p_target=hit.mean(), p_ruin=ruined.mean(), median_final=float(np.median(final)),
                p90_final=float(np.percentile(final, 90)),
                median_years_to_target=float(np.nanmedian(t_hit)) if hit.any() else None)


rows = []
for f in [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]:
    for yrs in [1, 3, 5]:
        r = simulate_paths(R, f, yrs, n=10_000)
        rows.append(dict(scenario="trading only", risk=f, years=yrs, **r))
# what if the edge were as good as the BEST in-sample fantasy (x3 the OOS edge)?
R_fantasy = R + 2 * R.mean()
for f in [0.05, 0.10, 0.25]:
    r = simulate_paths(R_fantasy, f, 3, n=10_000)
    rows.append(dict(scenario="fantasy edge x3", risk=f, years=3, **r))
# deposits
for dep in [50, 100, 200]:
    r = simulate_paths(R, 0.02, 10, deposit=dep, n=4_000)
    rows.append(dict(scenario=f"2% risk + ${dep}/month deposit", risk=0.02, years=10, **r))
    months_pure = int(np.ceil((10_000 - 31) / dep))
    rows.append(dict(scenario=f"just saving ${dep}/month (no trading)", risk=0, years=10,
                     p_target=1.0 if months_pure <= 120 else 0.0, p_ruin=0.0,
                     median_final=31 + dep * 120, p90_final=31 + dep * 120,
                     median_years_to_target=months_pure / 12))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "montecarlo.csv"), index=False)
print(res.round(4).to_string(index=False))
json.dump(dict(n=len(R), years=years_oos, per_year=trades_per_year, avgR=float(R.mean()),
               win=float(np.mean(R > 0)), kelly=float(R.mean() / R.var())),
          open(os.path.join(OUT, "system_summary.json"), "w"), indent=2)
