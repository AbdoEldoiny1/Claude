"""Building blocks shared by the rule miner and the hold-out test."""
import numpy as np
import pandas as pd

from lib import Costs, atr, rsi

costs = Costs()


def blocks(df):
    C, O, Hh, L = df.Close, df.Open, df.High, df.Low
    a = atr(df, 20)
    b = {}
    for n in [10, 20, 50, 100, 200]:
        b[f"C>SMA{n}"] = C > C.rolling(n).mean()
        b[f"C<SMA{n}"] = C < C.rolling(n).mean()
    r2, r14 = rsi(C, 2), rsi(C, 14)
    for x in [5, 10, 20]:
        b[f"RSI2<{x}"] = r2 < x
        b[f"RSI2>{100 - x}"] = r2 > 100 - x
    b["RSI14<30"], b["RSI14>70"] = r14 < 30, r14 > 70
    er = (C - C.shift(20)).abs() / C.diff().abs().rolling(20).sum()
    b["ER>0.3"], b["ER<0.2"] = er > 0.3, er < 0.2
    vr = a / atr(df, 100)
    b["VOL_HIGH"], b["VOL_LOW"] = vr > 1.2, vr < 0.8
    rg = Hh - L
    b["NR7"] = rg <= rg.rolling(7).min()
    b["INSIDE"] = (Hh < Hh.shift()) & (L > L.shift())
    b["OUTSIDE"] = (Hh > Hh.shift()) & (L < L.shift())
    clv = (C - L) / rg.replace(0, np.nan)
    b["CLOSE_TOP20"], b["CLOSE_BOT20"] = clv > 0.8, clv < 0.2
    b["UPDAY"], b["DOWNDAY"] = C > O, C < O
    for k in [5, 20]:
        b[f"R{k}>0"], b[f"R{k}<0"] = C > C.shift(k), C < C.shift(k)
    b["NEW20HI"] = Hh >= Hh.rolling(20).max()
    b["NEW20LO"] = L <= L.rolling(20).min()
    for d, nm in enumerate(["MON", "TUE", "WED", "THU", "FRI"]):
        b[nm] = pd.Series(df.index.weekday == d, index=df.index)
    gap = (O - C.shift()) / a
    b["GAP_UP"], b["GAP_DN"] = gap > 0.3, gap < -0.3
    up = C > C.shift()
    b["3UP"] = up & up.shift(1, fill_value=False) & up.shift(2, fill_value=False)
    dn = C < C.shift()
    b["3DN"] = dn & dn.shift(1, fill_value=False) & dn.shift(2, fill_value=False)
    b["BIG_BAR"] = rg > 1.5 * a
    names = list(b)
    M = np.column_stack([b[k].fillna(False).values.astype(bool) for k in names])
    return names, M, a.values


def simulate(sig, d, hold, O, a, start, end, c=None):
    """Signals at close i -> enter open i+1, exit open i+1+hold. Non-overlapping."""
    idx = np.flatnonzero(sig[start:end]) + start
    c = c or costs
    R, nxt = [], -1
    for i in idx:
        if i < nxt or i + 1 + hold >= len(O) or not np.isfinite(a[i]):
            continue
        pnl = d * (O[i + 1 + hold] - O[i + 1]) - c.spread - c.swap_per_night * hold * 1.4
        R.append(pnl / (2 * a[i]))
        nxt = i + 1 + hold
    return np.array(R)


def score(R, min_n=30):
    if len(R) < min_n or R.std() == 0:
        return -9.0
    return R.mean() / (R.std(ddof=1) / np.sqrt(len(R)))
