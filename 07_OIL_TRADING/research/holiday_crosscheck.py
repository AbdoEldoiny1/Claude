"""Cross-checks for the pre-holiday effect.

1) Other energy markets (EIA spot, no contract rolls): NY Harbor gasoline, NY Harbor heating oil,
   Henry Hub natural gas. If it is about traders squaring positions before a long closure, it should
   show up there too.
2) Is it just the stock market's well-known pre-holiday rise spilling over into oil?
   - the S&P 500's own pre-holiday effect, for context;
   - WTI pre-holiday return regressed on the S&P 500 return of the same day: what is left (alpha)?
   - WTI on pre-holiday days when stocks FELL.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
SKIP = ("2020-03-15", "2020-06-15")
rng = np.random.default_rng(3)
HOL = set(nymex_holidays().index)


def eia(name):
    x = pd.read_excel(os.path.join(DATA, "eia", name), sheet_name="Data 1", skiprows=2)
    s = pd.Series(x.iloc[:, 1].values, index=pd.to_datetime(x.iloc[:, 0])).dropna().sort_index()
    return s[s > 0]


def clean(r):
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    r = r[~r.index.isin(HOL)]
    return r[(r.index < SKIP[0]) | (r.index > SKIP[1])]


tt = lambda x: float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(len(x)))


def describe(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean_pct=round(float(x.mean() * 100), 3), median_pct=round(float(np.median(x) * 100), 3),
                win=round(float((x > 0).mean()), 3), t=round(tt(x), 2))


def placebo(r, days, draws=10000):
    counts = pd.Index(days.year).value_counts()
    pools = {y: r[r.index.year == y].values for y in counts.index}
    real = r.reindex(days).mean()
    sims = np.array([np.mean(np.concatenate([rng.choice(pools[y], c, replace=False) for y, c in counts.items()]))
                     for _ in range(draws)])
    return round(float((sims >= real).mean()), 4)


ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "fundamentals.py")}
exec(compile(open(ns["__file__"], encoding="utf-8").read().split("# weekly entries")[0], ns["__file__"], "exec"), ns)
spx = pd.read_csv(os.path.join(DATA, "SPX_1d.csv"), index_col=0, parse_dates=True).Close
series = {
    "WTI_tradable_splice": clean(ns["rf"]),
    "GASOLINE_NYH_spot": clean(eia("EER_EPMRU_PF4_Y35NY_DPGd.xls").pct_change()),
    "HEATING_OIL_NYH_spot": clean(eia("EER_EPD2F_PF4_Y35NY_DPGd.xls").pct_change()),
    "NATGAS_HenryHub_spot": clean(eia("RNGWHHDd.xls").pct_change()),
    "SP500": clean(spx.pct_change()),
}
res = {}
for k, r in series.items():
    ph = pre_holiday_days(r.index)
    x = r.reindex(ph.index).dropna()
    res[k] = dict(period=f"{r.index[0].date()}..{r.index[-1].date()}", all_days=describe(r), pre_holiday=describe(x),
                  placebo_p=placebo(r, x.index),
                  pre_1986_2005=describe(x[x.index < "2006"]), pre_2006_2026=describe(x[x.index >= "2006"]))

# WTI vs stocks on the same pre-holiday days
w = series["WTI_tradable_splice"]
ph = pre_holiday_days(w.index)
j = pd.DataFrame({"wti": w.reindex(ph.index), "spx": series["SP500"].reindex(ph.index)}).dropna()
X = np.c_[np.ones(len(j)), j.spx.values]
beta, *_ = np.linalg.lstsq(X, j.wti.values, rcond=None)
resid = j.wti.values - X @ beta
se = np.sqrt(np.diag(np.var(resid, ddof=2) * np.linalg.inv(X.T @ X)))
res["WTI_on_SP500_same_day"] = dict(n=len(j), alpha_pct=round(float(beta[0] * 100), 3), alpha_t=round(float(beta[0] / se[0]), 2),
                                    beta=round(float(beta[1]), 2), beta_t=round(float(beta[1] / se[1]), 2),
                                    corr=round(float(j.corr().iloc[0, 1]), 2))
res["WTI_when_stocks_fell"] = describe(j.wti[j.spx < 0])
res["WTI_when_stocks_rose"] = describe(j.wti[j.spx >= 0])
json.dump(res, open(os.path.join(OUT, "holiday_crosscheck.json"), "w"), indent=1)
for k, v in res.items():
    print(k, json.dumps(v))
