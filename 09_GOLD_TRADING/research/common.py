"""Shared loaders and statistics for the gold study (09_GOLD_TRADING).

Daily:  GLD (SPDR Gold Shares, NYSE close 16:00 New York, from 2004-11) is the main daily gold series: it holds
        bullion, so there is no futures roll in it. GC=F (COMEX front future, from 2000-08) jumps when Yahoo moves it
        to the next active month (contango) and closes at another time, so it is not used for returns.
Intraday: Exness XAUUSDc minute bars (the Standard Cent account's own bid and ask, 2015-08 ..), from exness_ticks.py.
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
EXNESS = os.path.join(DATA, "exness")
os.makedirs(OUT, exist_ok=True)
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)   # noqa: E731


def yahoo(name):
    d = pd.read_csv(os.path.join(DATA, f"{name}_1d.csv"), index_col=0, parse_dates=True)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d.Close > 0]


def gld():
    """GLD daily OHLC (unadjusted; GLD pays nothing out, so Adj Close = Close)."""
    return yahoo("GLD")[["Open", "High", "Low", "Close", "Volume"]]


def gc_front():
    """GC=F daily (Yahoo's front COMEX future). Not used as a return series: it jumps when Yahoo moves it to the next
    contract, and its close (settlement, 13:30 New York) is not GLD's (16:00), so the day-to-day gaps are too large to
    find those jumps reliably. Kept only to compare price levels."""
    return yahoo("GCF")[["Open", "High", "Low", "Close"]]


def exness_minutes(folder=EXNESS):
    """All Exness minute bars (bid and ask) with New York and London clock times (naive, local)."""
    files = sorted(glob.glob(os.path.join(folder, "days", "*_BID.parquet")))
    m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files],
                  ignore_index=True)
    m = m.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    u = pd.DatetimeIndex(m.ts).tz_localize("UTC")
    m["ny"] = u.tz_convert("America/New_York").tz_localize(None)
    m["ldn"] = u.tz_convert("Europe/London").tz_localize(None)
    return m


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return dict(n=int(len(x)))
    sd = x.std(ddof=1)
    return dict(n=int(len(x)), mean_pct=r3(x.mean() * 100), median_pct=r3(np.median(x) * 100),
                t=r3(x.mean() / sd * np.sqrt(len(x)) if sd > 0 else np.nan), winners=r3((x > 0).mean()))


def shuffle_p(a, b, draws=20000, seed=7):
    """Two-sided label-shuffle p-value for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    rng = np.random.default_rng(seed)
    allv, k, diff = np.concatenate([a, b]), len(a), a.mean() - b.mean()
    sims = np.empty(draws)
    for i in range(draws):
        p = rng.permutation(len(allv))
        sims[i] = allv[p[:k]].mean() - allv[p[k:]].mean()
    return r3((np.abs(sims) >= abs(diff)).mean())


def placebo_same_weekday_year(r, days, draws=20000, seed=31):
    """One-sided: share of random day sets (same weekday and year as each real day, drawn from r's other days) whose
    mean return is at least the real mean. r: daily return Series; days: the event days (in r's index)."""
    days = pd.DatetimeIndex([d for d in days if d in r.index])
    if len(days) < 5:
        return None
    rng = np.random.default_rng(seed)
    others = r.drop(days)
    pools = {k: g.values for k, g in others.groupby([others.index.year, others.index.dayofweek])}
    keys = list(zip(days.year, days.dayofweek))
    real = r.loc[days].mean()
    tot = np.zeros(draws)
    for k in keys:
        pool = pools.get(k)
        if pool is None or not len(pool):
            return None
        tot += pool[rng.integers(0, len(pool), draws)]
    return r3((tot / len(keys) >= real).mean())


def perf(ret, per_year=252):
    """Annualised return, vol, Sharpe, max drawdown of a daily (log or simple) return series."""
    ret = pd.Series(ret).dropna()
    if len(ret) < 20:
        return dict(n=int(len(ret)))
    eq = np.exp(np.log1p(ret).cumsum())
    dd = (eq / eq.cummax() - 1).min()
    ann = np.exp(np.log1p(ret).mean() * per_year) - 1
    vol = ret.std() * np.sqrt(per_year)
    return dict(n=int(len(ret)), ann_return_pct=r3(ann * 100), ann_vol_pct=r3(vol * 100),
                sharpe=r3(ret.mean() / ret.std() * np.sqrt(per_year) if ret.std() > 0 else np.nan),
                max_drawdown_pct=r3(dd * 100))
