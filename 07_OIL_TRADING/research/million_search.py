"""ONE MILLION strategies.

Every combination of 1, 2 or 3 conditions out of 81 building blocks
x 6 holding periods x long/short  = 88,641 x 12 = 1,063,692 strategies.

They are all scored at once with matrix algebra on WTI 2000-2015 (in-sample).
Then:
  * the same million are scored on a NULL WORLD: identical market, but the
    future moves are shuffled, so by construction NO rule can have an edge.
    If the real market produces about as many 'amazing' strategies as the
    null world, those strategies are luck, not skill.
  * the best in-sample strategies are re-tested exactly (no overlapping trades)
    on 2016-2026 and on three other markets (Brent, heating oil, gasoline).
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from lib import Costs, load, atr, rsi  # noqa: E402
from rules import simulate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
HOLDS = [1, 2, 3, 5, 10, 20]
MIN_N = 40


def blocks_ext(df):
    C, O, Hh, L = df.Close, df.Open, df.High, df.Low
    a = atr(df, 20)
    b = {}
    for n in [5, 10, 20, 50, 100, 200]:
        sma = C.rolling(n).mean()
        b[f"C>SMA{n}"], b[f"C<SMA{n}"] = C > sma, C < sma
    for f_, s_ in [(10, 30), (20, 50)]:
        e1, e2 = C.ewm(span=f_, adjust=False).mean(), C.ewm(span=s_, adjust=False).mean()
        b[f"EMA{f_}>{s_}"], b[f"EMA{f_}<{s_}"] = e1 > e2, e1 < e2
    r2, r14 = rsi(C, 2), rsi(C, 14)
    for x in [5, 10, 20]:
        b[f"RSI2<{x}"], b[f"RSI2>{100 - x}"] = r2 < x, r2 > 100 - x
    b["RSI14<30"], b["RSI14>70"], b["RSI14>50"], b["RSI14<50"] = r14 < 30, r14 > 70, r14 > 50, r14 < 50
    er = (C - C.shift(20)).abs() / C.diff().abs().rolling(20).sum()
    b["ER>0.3"], b["ER<0.2"] = er > 0.3, er < 0.2
    vr = a / atr(df, 100)
    b["VOL_HIGH"], b["VOL_LOW"] = vr > 1.2, vr < 0.8
    pct = a.rolling(250).rank(pct=True)
    b["VOL_TOP20%"], b["VOL_BOT20%"] = pct > 0.8, pct < 0.2
    b["ATR5>ATR20"], b["ATR5<ATR20"] = atr(df, 5) > a, atr(df, 5) < a
    rg = Hh - L
    b["NR7"] = rg <= rg.rolling(7).min()
    b["INSIDE"] = (Hh < Hh.shift()) & (L > L.shift())
    b["OUTSIDE"] = (Hh > Hh.shift()) & (L < L.shift())
    b["BIG_BAR"], b["HUGE_BAR"], b["TINY_BAR"] = rg > 1.5 * a, rg > 2 * a, rg < 0.5 * a
    clv = (C - L) / rg.replace(0, np.nan)
    b["CLOSE_TOP20"], b["CLOSE_BOT20"] = clv > 0.8, clv < 0.2
    b["UPDAY"], b["DOWNDAY"] = C > O, C < O
    d1 = C.diff()
    b["R1>1ATR"], b["R1<-1ATR"] = d1 > a, d1 < -a
    for k in [5, 10, 20, 60]:
        b[f"R{k}>0"], b[f"R{k}<0"] = C > C.shift(k), C < C.shift(k)
    for n in [10, 20, 55]:
        b[f"NEW{n}HI"], b[f"NEW{n}LO"] = Hh >= Hh.rolling(n).max(), L <= L.rolling(n).min()
    pos = (C - L.rolling(20).min()) / (Hh.rolling(20).max() - L.rolling(20).min())
    b["CHAN_TOP20"], b["CHAN_BOT20"] = pos > 0.8, pos < 0.2
    m20, s20 = C.rolling(20).mean(), C.rolling(20).std()
    b["ABOVE_BB"], b["BELOW_BB"] = C > m20 + 2 * s20, C < m20 - 2 * s20
    for d, nm in enumerate(["MON", "TUE", "WED", "THU", "FRI"]):
        b[nm] = pd.Series(df.index.weekday == d, index=df.index)
    dom = pd.Series(df.index.day, index=df.index)
    b["MONTH_START"], b["MONTH_END"] = dom <= 7, dom >= 24
    gap = (O - C.shift()) / a
    b["GAP_UP"], b["GAP_DN"] = gap > 0.3, gap < -0.3
    up, dn = C > C.shift(), C < C.shift()
    b["3UP"] = up & up.shift(1, fill_value=False) & up.shift(2, fill_value=False)
    b["3DN"] = dn & dn.shift(1, fill_value=False) & dn.shift(2, fill_value=False)
    b["5UP"] = b["3UP"] & up.shift(3, fill_value=False) & up.shift(4, fill_value=False)
    b["5DN"] = b["3DN"] & dn.shift(3, fill_value=False) & dn.shift(4, fill_value=False)
    s50, s200 = C.rolling(50).mean(), C.rolling(200).mean()
    b["BULL_REGIME"], b["BEAR_REGIME"] = (C > s200) & (s50 > s200), (C < s200) & (s50 < s200)
    b["C>PREV_HIGH"], b["C<PREV_LOW"] = C > Hh.shift(), C < L.shift()
    names = list(b)
    M = np.column_stack([b[k].fillna(False).values.astype(bool) for k in names])
    return names, M, a.values


def moments(M, x, c, valid):
    """For every single/pair/triple of columns of M, the weighted sums needed
    for mean and variance of R. Returns dict of arrays shaped (B,B,B):
    entry [i,j,k] = sum over days where cond i AND j AND k hold."""
    sel = np.flatnonzero(valid)
    Mv = M[sel].astype(np.float32)
    x, c = x[sel], c[sel]
    B = M.shape[1]
    W = {"n": np.ones_like(x), "x": x, "c": c, "xx": x * x, "cc": c * c, "xc": x * c}
    out = {}
    for key, w in W.items():
        w = np.nan_to_num(w).astype(np.float32)
        T3 = np.empty((B, B, B), np.float32)
        for k in range(B):
            T3[k] = (Mv * (w * Mv[:, k])[:, None]).T @ Mv
        out[key] = T3
    return out


def stats_from(mom, h):
    """Turn the moment tensors into mean R and t-stat for the unique (i<=j<=k)
    combinations, long and short. Singles are [i,i,i], pairs [i,i,j]."""
    B = mom["n"].shape[0]
    combos = [(i, i, i) for i in range(B)] + [(i, i, j) for i, j in itertools.combinations(range(B), 2)] \
        + list(itertools.combinations(range(B), 3))
    idx = np.array(combos)
    g = {k: v[idx[:, 2], idx[:, 1], idx[:, 0]].astype(np.float64) for k, v in mom.items()}
    n = g["n"]
    res = {}
    for d, sgn in (("L", 1), ("S", -1)):
        sR = sgn * g["x"] - g["c"]
        sRR = g["xx"] - 2 * sgn * g["xc"] + g["cc"]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = sR / n
            var = (sRR - n * mean ** 2) / (n - 1)
            t = mean / np.sqrt(var / n) / np.sqrt(h)       # overlap-adjusted
        res[d] = (mean, t)
    return idx, n, res


def run(M, O, a, start, end, shuffle_seed=None):
    rows = []
    rng = np.random.default_rng(shuffle_seed)
    for h in HOLDS:
        T = len(O)
        x = np.full(T, np.nan); c = np.full(T, np.nan)
        i = np.arange(T)
        ok = (i + 1 + h < T) & np.isfinite(a) & (a > 0)
        x[ok] = (O[i[ok] + 1 + h] - O[i[ok] + 1]) / (2 * a[ok])
        c[ok] = (Costs().spread + Costs().swap_per_night * h * 1.4) / (2 * a[ok])
        valid = ok & (i >= start) & (i < end)
        if shuffle_seed is not None:                     # null world: break any link
            seg = np.flatnonzero(valid)
            x[seg] = x[rng.permutation(seg)]
        mom = moments(M, x, c, valid)
        idx, n, res = stats_from(mom, h)
        for d in ("L", "S"):
            mean, t = res[d]
            rows.append(pd.DataFrame({"i": idx[:, 0], "j": idx[:, 1], "k": idx[:, 2], "hold": h, "dir": d,
                                      "n": n.astype(np.int32), "meanR": mean.astype(np.float32),
                                      "t": t.astype(np.float32)}))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    t0 = time.time()
    wti = load(os.path.join(ROOT, "data/CLF_1d.csv"))
    wti = wti[~((wti.index >= "2020-03-15") & (wti.index <= "2020-06-15"))]
    names, M, a = blocks_ext(wti)
    O = wti.Open.values
    cut = int(np.searchsorted(wti.index.values, np.datetime64("2016-01-01")))
    print("building blocks:", len(names), flush=True)

    real_is = run(M, O, a, 250, cut)
    print(f"strategies scored (in-sample): {len(real_is):,}   [{time.time() - t0:.0f}s]", flush=True)
    real_oos = run(M, O, a, cut, len(O))
    print(f"strategies scored (out-of-sample): {len(real_oos):,}   [{time.time() - t0:.0f}s]", flush=True)
    nulls = [run(M, O, a, 250, cut, shuffle_seed=s) for s in (1, 2, 3)]
    print(f"null worlds scored: 3 x {len(nulls[0]):,}   [{time.time() - t0:.0f}s]", flush=True)

    ok = real_is.n >= MIN_N
    summary = {"blocks": len(names), "strategies": int(len(real_is)),
               "with_enough_trades": int(ok.sum())}
    for thr in [2, 3, 4, 5]:
        summary[f"real_IS_t>{thr}"] = int((real_is.t[ok] > thr).sum())
        summary[f"null_IS_t>{thr}"] = float(np.mean([(nu.t[nu.n >= MIN_N] > thr).sum() for nu in nulls]))
    summary["best_real_IS_t"] = float(real_is.t[ok].max())
    summary["best_null_IS_t"] = float(np.mean([nu.t[nu.n >= MIN_N].max() for nu in nulls]))
    both = ok & (real_oos.n >= 20)
    summary["corr_IS_OOS_t"] = float(np.corrcoef(real_is.t[both], real_oos.t[both])[0, 1])
    top = real_is[ok].nlargest(1000, "t").index
    summary["top1000_IS_mean_t"] = float(real_is.t[top].mean())
    summary["top1000_OOS_mean_t"] = float(real_oos.t[top].mean())
    summary["top1000_OOS_positive_share"] = float((real_oos.meanR[top] > 0).mean())
    summary["all_OOS_positive_share"] = float((real_oos.meanR[both] > 0).mean())
    print(json.dumps(summary, indent=2), flush=True)

    # exact re-test of the 2,000 best in-sample strategies on unseen years & markets
    others = {}
    for mkt, path in [("BRENT", "data/BZF_1d.csv"), ("HEATING_OIL", "data/HOF_1d.csv"),
                      ("GASOLINE", "data/RBF_1d.csv")]:
        df = load(os.path.join(ROOT, path))
        nm, Mx, ax = blocks_ext(df)
        assert nm == names
        cst = Costs() if mkt == "BRENT" else Costs().scaled(df.Close.median() / 60.0)
        others[mkt] = (Mx, df.Open.values, ax, cst)
    best = real_is[ok].nlargest(2000, "t")
    rows = []
    for r in best.itertuples():
        conds = sorted({r.i, r.j, r.k})
        d = 1 if r.dir == "L" else -1
        sig = M[:, conds].all(axis=1)
        Ri = simulate(sig, d, r.hold, O, a, 250, cut)
        Ro = simulate(sig, d, r.hold, O, a, cut, len(O))
        row = dict(rule=" AND ".join(names[c_] for c_ in conds) + f" -> {'BUY' if d == 1 else 'SELL'} {r.hold}d",
                   IS_n=len(Ri), IS_R=Ri.mean(), OOS_n=len(Ro), OOS_R=Ro.mean() if len(Ro) else np.nan,
                   OOS_t=Ro.mean() / (Ro.std(ddof=1) / np.sqrt(len(Ro))) if len(Ro) > 5 else np.nan)
        for mkt, (Mx, Ox, ax, cst) in others.items():
            Rx = simulate(Mx[:, conds].all(axis=1), d, r.hold, Ox, ax, 250, len(Ox), c=cst)
            row[f"{mkt}_R"] = Rx.mean() if len(Rx) else np.nan
            row[f"{mkt}_t"] = Rx.mean() / (Rx.std(ddof=1) / np.sqrt(len(Rx))) if len(Rx) > 5 else np.nan
        rows.append(row)
    ex = pd.DataFrame(rows)
    surv = ex[(ex.OOS_t > 2) & (ex.BRENT_t > 2) & (ex.HEATING_OIL_R > 0) & (ex.GASOLINE_R > 0)]
    summary.update(top2000_exact_OOS_mean_R=float(ex.OOS_R.mean()),
                   top2000_exact_IS_mean_R=float(ex.IS_R.mean()))
    summary["top2000_OOS_t_gt_2"] = int((ex.OOS_t > 2).sum())
    summary["survivors_all_4_tests"] = int(len(surv))
    ex.to_csv(os.path.join(OUT, "million_top2000_exact.csv"), index=False)
    surv.to_csv(os.path.join(OUT, "million_survivors.csv"), index=False)
    json.dump(summary, open(os.path.join(OUT, "million_summary.json"), "w"), indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(json.dumps(summary, indent=2))
    print("\nSURVIVORS (OOS t>2, Brent t>2, positive on heating oil and gasoline):")
    print(surv.round(3).to_string(index=False) if len(surv) else "none")
    # histogram data for the report: IS t distribution real vs null
    bins = np.arange(-6, 8.5, 0.5)
    hist = dict(bins=bins.tolist(),
                real=np.histogram(real_is.t[ok], bins)[0].tolist(),
                null=np.histogram(nulls[0].t[nulls[0].n >= MIN_N], bins)[0].tolist())
    json.dump(hist, open(os.path.join(OUT, "million_hist.json"), "w"))
    print(f"done in {time.time() - t0:.0f}s")
