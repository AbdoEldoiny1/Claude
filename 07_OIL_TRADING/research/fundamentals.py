"""Phase A of the deep search: academic commodity factors and physical fundamentals.

Signals never tested before in this lab (all fixed before looking at results):
  term structure (EIA curve, 1986-2024)
    BASIS_MOM_12m / 6m   Boons & Prado (2019): front-contract momentum minus second-contract momentum
    SLOPE_CHANGE_4w      backwardation getting steeper -> long
  physical fundamentals (EIA weekly, vs the same week of the previous 5 years)
    CRUDE_STOCKS_DEV     crude stocks below normal -> long
    CUSHING_DEV          Cushing (delivery point) stocks below normal -> long
    CRUDE_DRAW_SURPRISE  weekly change smaller than the normal change for that week -> long
    PRODUCTS_DEV         gasoline + distillate stocks below normal -> long
    REFINERY_UTIL_DEV    refineries running harder than normal -> long
    DEMAND_DEV           product supplied (4-week avg) above normal -> long
  positioning (CFTC legacy report, 1986-2026)
    HEDGING_PRESSURE     commercials unusually net short -> long (hedging-pressure premium)
    OI_GROWTH_52w        Hong & Yogo (2012): open interest growing -> long
    SPEC_CONTRARIAN      speculators at extremes -> fade
  volatility
    VRP                  implied (OVX) above realized volatility -> long
  baseline
    CARRY_LONG_ONLY      backwardation -> long (the strategy we already have)

Weekly decisions at the last close of each week, data strictly earlier than that close:
EIA weekly data from its Wednesday release, COT from the Friday release of the week before.
P&L: rolled front WTI (EIA C1/C2, rolled on the exchange calendar) to April 2024, USO after.
Split: signals that start before 1996 -> choose <2006, judge >=2006; later ones -> <2016 / >=2016.
Costs: 0.035% per unit of position change, 0.10% per week in a position.
Significance: family-wise null (all signals circularly shifted by one common random offset).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
HALF_SPREAD, SWAP_WEEK, N_NULL = 0.00035, 0.0010, 2000
rng = np.random.default_rng(17)

# ------------------------------------------------------------------ rolled front / second returns
raw = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), index_col=0, parse_dates=True).sort_index()
cv = raw[["RCLC1", "RCLC2", "RCLC3", "RCLC4"]].dropna()
cv = cv[cv.index >= "1986-01-01"]
cv.columns = ["C1", "C2", "C3", "C4"]
c1, c2, c3 = cv.C1.values, cv.C2.values, cv.C3.values


def roll_days(days):
    out = set()
    for per in pd.period_range(days[0], days[-1], freq="M"):
        d25 = pd.Timestamp(per.year, per.month, 25)
        prior = days[days < d25]
        if len(prior) < 4:
            continue
        ref_pos = len(prior) if d25 in days else len(prior) - 1
        if ref_pos - 2 < len(days):
            out.add(days[ref_pos - 2])
    return out


def refine(rd):
    out = set()
    for d in rd:
        p = cv.index.get_loc(d)
        best, best_sc = p, -np.inf
        for q in range(max(1, p - 2), min(len(cv), p + 3)):
            sc = (abs(c1[q] - c1[q - 1]) + abs(c2[q] - c2[q - 1])) - (abs(c1[q] - c2[q - 1]) + abs(c2[q] - c3[q - 1]))
            if sc > best_sc:
                best, best_sc = q, sc
        out.add(cv.index[best])
    return out


RD = refine(roll_days(cv.index))
roll = np.array([d in RD for d in cv.index])
r1, r2 = np.zeros(len(cv)), np.zeros(len(cv))
for t in range(1, len(cv)):
    r1[t] = c1[t] / (c2[t - 1] if roll[t] else c1[t - 1]) - 1
    r2[t] = c2[t] / (c3[t - 1] if roll[t] else c2[t - 1]) - 1
black = (cv.index >= "2020-04-01") & (cv.index <= "2020-05-31")
r1[black] = r2[black] = 0.0
r1, r2 = pd.Series(r1, index=cv.index), pd.Series(r2, index=cv.index)

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").Close.sort_index()
end_eia = cv.index[-1]
rf = pd.concat([r1, uso.pct_change()[uso.index > end_eia]]).sort_index()      # tradable daily returns
rv20 = rf.rolling(20).std() * np.sqrt(252)

# weekly entries = last trading day of each week
days = rf.index
iso = days.isocalendar()
entries = pd.DatetimeIndex(pd.Series(days, index=days).groupby([iso.year.values, iso.week.values]).max().sort_values().values)
logcum = np.log1p(rf).cumsum()
wret = np.expm1(logcum.reindex(entries).diff().shift(-1)).dropna()               # entry close -> next entry close
entries = wret.index
R = wret.values


def asof_before(series, at, max_age_days=21):
    s = series.dropna()
    idx = s.index.searchsorted(at, side="left") - 1
    ok = idx >= 0
    vals = np.full(len(at), np.nan)
    vals[ok] = s.values[idx[ok]]
    last = np.full(len(at), np.datetime64("NaT"), dtype="datetime64[ns]")
    last[ok] = s.index.values[idx[ok]]
    vals[(at.values - last) > np.timedelta64(max_age_days, "D")] = np.nan
    return vals


def seasonal_dev(x, years=5):
    """Deviation from the mean of the same week in the previous `years` years (weekly series)."""
    past = pd.concat([x.shift(52 * k) for k in range(1, years + 1)], axis=1)
    return x - past.mean(axis=1, skipna=False)


def sgn(v):
    out = np.sign(v)
    out[np.isnan(v)] = np.nan
    return out


S = {}
# --- term structure
cr1, cr2 = np.log1p(r1).cumsum(), np.log1p(r2).cumsum()
for n, L in (("BASIS_MOM_12m", 252), ("BASIS_MOM_6m", 126)):
    bm = (cr1 - cr1.shift(L)) - (cr2 - cr2.shift(L))
    S[n] = sgn(asof_before(bm, entries, 7))
slope = np.log(cv.C1 / cv.C2).where(~black)
S["SLOPE_CHANGE_4w"] = sgn(asof_before(slope - slope.shift(20), entries, 7))
S["CARRY_LONG_ONLY"] = np.where(np.isnan(asof_before(slope, entries, 7)), np.nan, (asof_before(slope, entries, 7) > 0) * 1.0)

# --- EIA weekly fundamentals: week ending Friday E is public Wednesday E+5 -> usable from E+6
w = pd.read_csv(os.path.join(DATA, "eia_weekly.csv"), index_col=0, parse_dates=True).sort_index()
avail = lambda s: pd.Series(s.values, index=s.index + pd.Timedelta(days=6))
S["CRUDE_STOCKS_DEV"] = -sgn(asof_before(avail(seasonal_dev(w.crude_stocks_exSPR.dropna())), entries))
S["CUSHING_DEV"] = -sgn(asof_before(avail(seasonal_dev(w.cushing_stocks.dropna())), entries))
S["CRUDE_DRAW_SURPRISE"] = -sgn(asof_before(avail(seasonal_dev(w.crude_stocks_exSPR.dropna().diff())), entries))
prod = (w.gasoline_stocks + w.distillate_stocks).dropna()
S["PRODUCTS_DEV"] = -sgn(asof_before(avail(seasonal_dev(prod)), entries))
S["REFINERY_UTIL_DEV"] = sgn(asof_before(avail(seasonal_dev(w.refinery_util_pct.dropna())), entries))
S["DEMAND_DEV"] = sgn(asof_before(avail(seasonal_dev(w.product_supplied.dropna().rolling(4).mean())), entries))

# --- legacy COT: report dated Tuesday T, released Friday T+3 after the close -> usable from T+4
cot = pd.read_csv(os.path.join(DATA, "cot_legacy_wti.csv"), parse_dates=["report_date"]).set_index("report_date").sort_index()
cav = lambda s: pd.Series(s.values, index=s.index + pd.Timedelta(days=4))
z156 = lambda s: (s - s.rolling(156, min_periods=104).mean()) / s.rolling(156, min_periods=104).std()
hp = z156((cot.c_short - cot.c_long) / cot.oi)
v = asof_before(cav(hp), entries)
S["HEDGING_PRESSURE"] = np.where(np.isnan(v), np.nan, np.where(v > 1, 1.0, np.where(v < -1, -1.0, 0.0)))
S["OI_GROWTH_52w"] = sgn(asof_before(cav(cot.oi / cot.oi.shift(52) - 1), entries))
v = asof_before(cav(z156((cot.nc_long - cot.nc_short) / cot.oi)), entries)
S["SPEC_CONTRARIAN"] = np.where(np.isnan(v), np.nan, np.where(v < -1.5, 1.0, np.where(v > 1.5, -1.0, 0.0)))

# --- volatility risk premium
ovx = pd.read_csv(os.path.join(DATA, "OVX_1d.csv"), parse_dates=["Date"]).set_index("Date").Close.sort_index()
S["VRP"] = sgn(asof_before(ovx / 100 - rv20.reindex(ovx.index), entries, 7))

S = pd.DataFrame(S, index=entries)
NAMES = list(S.columns)


def strat(pos):
    p = np.nan_to_num(np.asarray(pos, float))
    dp = np.abs(np.diff(np.concatenate([[0.0], p])))
    return p * R - dp * HALF_SPREAD - (p != 0) * SWAP_WEEK


def tstat(x):
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 20 and x.std() > 0 else 0.0


def stats(x, p):
    eq = np.cumprod(1 + x)
    mu, sd = x.mean(), x.std(ddof=1)
    return dict(weeks=int(len(x)), in_market=round(float((p != 0).mean()), 2), ann_return=round(float(mu * 52), 4),
                sharpe=round(float(mu / sd * np.sqrt(52)), 2) if sd > 0 else 0.0, t=round(tstat(x), 2),
                maxdd=round(float((eq / np.maximum.accumulate(eq) - 1).min()), 3))


first = {n: entries[np.isfinite(S[n].values)][0] for n in NAMES}
split = {n: pd.Timestamp("2006-01-01") if first[n] < pd.Timestamp("1996-01-01") else pd.Timestamp("2016-01-01") for n in NAMES}


def masks(n, Sx):
    d = np.isfinite(Sx[n].values)
    return d & (entries < split[n]), d & (entries >= split[n])


rows, oos_t = [], {}
for n in NAMES:
    sr = strat(S[n])
    i, o = masks(n, S)
    a, b = stats(sr[i], np.nan_to_num(S[n].values[i])), stats(sr[o], np.nan_to_num(S[n].values[o]))
    oos_t[n] = b["t"]
    rows.append(dict(signal=n, first=str(first[n].date()), split=str(split[n].date()),
                     **{f"IS_{k}": v for k, v in a.items()}, **{f"OOS_{k}": v for k, v in b.items()}))
table = pd.DataFrame(rows)

# combination: pick on each signal's own IS (t >= 1.0, baseline carry excluded), judge on 2016+
COMBO_OOS = entries >= pd.Timestamp("2016-01-01")


def pick(Sx):
    keep = []
    for n in NAMES:
        if n == "CARRY_LONG_ONLY":
            continue
        i, _ = masks(n, Sx)
        if tstat(strat(Sx[n])[i]) >= 1.0:
            keep.append(n)
    return keep


def combo_pos(Sx, keep):
    if not keep:
        return np.zeros(len(entries))
    return np.nan_to_num(np.nanmean(np.vstack([Sx[n].values for n in keep]), axis=0))


keep = pick(S)
cp = combo_pos(S, keep)
real_combo = stats(strat(cp)[COMBO_OOS], cp[COMBO_OOS])

max_null, combo_null = [], []
for k in range(N_NULL):
    off = int(rng.integers(104, len(entries) - 104))
    Sx = pd.DataFrame({n: np.roll(S[n].values, off) for n in NAMES}, index=entries)
    max_null.append(max(tstat(strat(Sx[n])[masks(n, Sx)[1]]) for n in NAMES))
    kx = pick(Sx)
    combo_null.append(tstat(strat(combo_pos(Sx, kx))[COMBO_OOS]) if kx else np.nan)
max_null, combo_null = np.array(max_null), np.array(combo_null)
table["OOS_p_family"] = [round(float((max_null >= oos_t[n]).mean()), 3) for n in NAMES]
table.to_csv(os.path.join(OUT, "fundamentals_signals.csv"), index=False)
cn = combo_null[np.isfinite(combo_null)]
res = dict(weeks=int(len(entries)), first=str(entries[0].date()), last=str(entries[-1].date()),
           null_max_oos_t=dict(p50=round(float(np.median(max_null)), 2), p95=round(float(np.quantile(max_null, .95)), 2)),
           combo_selected=keep, combo_OOS_2016_2026=real_combo,
           combo_p_null=round(float((cn >= real_combo["t"]).mean()), 3) if len(cn) else None)
json.dump(res, open(os.path.join(OUT, "fundamentals.json"), "w"), indent=2)
pd.set_option("display.width", 250)
print(table[["signal", "first", "split", "IS_sharpe", "IS_t", "OOS_weeks", "OOS_in_market", "OOS_ann_return",
             "OOS_sharpe", "OOS_t", "OOS_maxdd", "OOS_p_family"]].to_string(index=False))
print(json.dumps(res, indent=2))
