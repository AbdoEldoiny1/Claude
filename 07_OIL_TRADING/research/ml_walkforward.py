"""Machine-learning test with strict walk-forward (no peeking):
for each test year Y the models are trained only on data before Y (with a purge gap).

Target  : direction of the next 5-day move (open t+1 -> open t+6)
Trading : one decision every 5 days (non-overlapping), long if p>0.5+m, short if p<0.5-m
R unit  : 2 x ATR(20); costs = spread + 5 nights swap
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, atr, rsi  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
H = 5


def features(df):
    C, O, Hh, L = df.Close, df.Open, df.High, df.Low
    a = atr(df, 20)
    f = pd.DataFrame(index=df.index)
    for k in [1, 2, 5, 10, 20, 60]:
        f[f"r{k}"] = (C - C.shift(k)) / a
    for n in [20, 50, 200]:
        f[f"dma{n}"] = (C - C.rolling(n).mean()) / a
    f["rsi2"] = rsi(C, 2)
    f["rsi14"] = rsi(C, 14)
    f["volreg"] = a / atr(df, 100)
    f["range"] = (Hh - L) / a
    f["er20"] = (C - C.shift(20)).abs() / C.diff().abs().rolling(20).sum()
    f["gap"] = (O - C.shift()) / a
    f["chanpos"] = (C - L.rolling(20).min()) / (Hh.rolling(20).max() - L.rolling(20).min())
    f["clv"] = (C - L) / (Hh - L).replace(0, np.nan)
    f["dow"] = df.index.weekday
    fwd = O.shift(-(1 + H)) - O.shift(-1)
    return f, fwd, a


models = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
    "gboost": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                 subsample=0.7, random_state=0),
    "forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=50,
                                             random_state=0, n_jobs=-1),
}

rows = []
costs = Costs()
for mkt, path, black in [("WTI", "data/CLF_1d.csv", ("2020-03-15", "2020-06-15")),
                         ("BRENT", "data/BZF_1d.csv", None)]:
    df = load(os.path.join(ROOT, path))
    X, fwd, a = features(df)
    data = X.assign(fwd=fwd, a=a).dropna()
    if black:
        data = data[~((data.index >= black[0]) & (data.index <= black[1]))]
    data = data.iloc[::H]                                  # non-overlapping decisions
    y = (data.fwd > 0).astype(int)
    years = sorted(set(data.index.year))
    first_test = years[0] + 6
    for name, mk in models.items():
        preds = []
        for Y in range(first_test, years[-1] + 1):
            tr = data.index < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=10)   # purge gap
            te = data.index.year == Y
            if te.sum() == 0:
                continue
            m = mk().fit(data.loc[tr, X.columns], y[tr])
            p = m.predict_proba(data.loc[te, X.columns])[:, 1]
            preds.append(pd.Series(p, index=data.index[te]))
        p = pd.concat(preds)
        d = data.loc[p.index]
        acc = ((p > 0.5).astype(int) == y.loc[p.index]).mean()
        for mrg in [0.0, 0.03, 0.06]:
            side = np.where(p > 0.5 + mrg, 1, np.where(p < 0.5 - mrg, -1, 0))
            mask = side != 0
            R = (side[mask] * d.fwd.values[mask] - costs.spread - costs.swap_per_night * 7) / (2 * d.a.values[mask])
            t = R.mean() / (R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 2 else np.nan
            rows.append(dict(market=mkt, model=name, margin=mrg, test_from=first_test,
                             accuracy=round(acc, 4), trades=int(mask.sum()),
                             win=float((R > 0).mean()) if len(R) else np.nan,
                             avgR=float(R.mean()) if len(R) else np.nan, tstat=float(t)))
        print(mkt, name, "walk-forward accuracy", round(acc, 4), flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "ml_walkforward.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
