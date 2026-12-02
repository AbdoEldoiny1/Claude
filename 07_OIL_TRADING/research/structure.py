"""Real pricing-structure 'loopholes' in crude oil, tested on EIA data.

A  CARRY        : backwardation (C1 > C2) -> long the front contract, contango -> short.
                  Documented in the academic literature as the main source of commodity
                  futures returns. Returns are built by holding the front contract and
                  rolling at expiry (exactly what a rolling USOIL CFD does).
B  INDEX ROLL   : commodity index funds (GSCI/BCOM) roll billions from C1 to C2 on the
                  5th-9th business day of each month. Front-run with a calendar spread.
C  BRENT-WTI    : spot spread is tied by transport/storage arbitrage -> fade extremes.
                  Entries/exits are delayed one day to remove the fake mean reversion that
                  comes from Brent and WTI closing at different times of day.
D  EXPIRY       : does the front contract drift in its last days before expiry?
E  SEASONALITY  : month-of-year effects on rolled front-month returns (stable or noise?).

Split: in-sample 1986-2005, out-of-sample 2006-2024 (curve data ends Apr-2024);
Brent-WTI spot: in-sample 1988-2009, out-of-sample 2010-2026.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results")
SPREAD = 0.05          # $/bbl per leg per round trip
ROLL_COST = 0.03       # $/bbl per monthly CFD roll

raw = pd.read_csv(os.path.join(ROOT, "data/eia/eia_curve_spot.csv"), index_col=0, parse_dates=True).sort_index()
cv = raw[["RCLC1", "RCLC2", "RCLC3", "RCLC4"]].dropna()
cv = cv[cv.index >= "1986-01-01"]
cv.columns = ["C1", "C2", "C3", "C4"]
black = (cv.index >= "2020-04-01") & (cv.index <= "2020-05-31")


# ---- roll calendar: NYMEX WTI last trade = 3 business days before the 25th
#      (or before the last business day preceding the 25th if it is not one)
def roll_days(idx):
    days = pd.DatetimeIndex(idx)
    out = set()
    for per in pd.period_range(days[0], days[-1], freq="M"):
        d25 = pd.Timestamp(per.year, per.month, 25)
        prior = days[days < d25]
        if len(prior) < 4:
            continue
        ref_pos = len(prior) if d25 in days else len(prior) - 1   # position of 25th or last bday before
        ltd_pos = ref_pos - 3
        if ltd_pos + 1 < len(days):
            out.add(days[ltd_pos + 1])            # first day the next contract is C1
    return out


RD0 = roll_days(cv.index)
c1, c2, c3 = cv.C1.values, cv.C2.values, cv.C3.values


def refine(rd):
    """Calendar gives the expected roll day; the data picks the exact day within +-2
    (the day on which C1 continues yesterday's C2 and C2 continues yesterday's C3)."""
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


RD = refine(RD0)
pnl = np.zeros(len(cv))           # $/bbl for holding one barrel of the front contract
is_roll = np.array([d in RD for d in cv.index])
for t in range(1, len(cv)):
    pnl[t] = (c1[t] - c2[t - 1]) if is_roll[t] else (c1[t] - c1[t - 1])
pnl[black] = 0.0
check = pd.Series(np.abs(c1[1:] - c2[:-1]) < np.abs(c1[1:] - c1[:-1]), index=cv.index[1:])
roll_agree = float(check[is_roll[1:]].mean())
scale = pd.Series(np.abs(c1), index=cv.index).rolling(20).mean().shift(1).values   # $ -> % of price


def perf(daily_pnl_pct, label, idx):
    s = pd.Series(daily_pnl_pct, index=idx).fillna(0)
    out = {}
    for tag, part in (("IS", s[s.index < "2006-01-01"]), ("OOS", s[s.index >= "2006-01-01"])):
        yrs = len(part) / 252
        ann = part.mean() * 252
        vol = part.std() * np.sqrt(252)
        eq = (1 + part).cumprod()
        out[tag] = dict(ann_return=round(float(ann), 4), sharpe=round(float(ann / vol), 3) if vol > 0 else None,
                        t=round(float(ann / vol * np.sqrt(yrs)), 2) if vol > 0 else None,
                        maxdd=round(float((eq / eq.cummax() - 1).min()), 3))
    return {label: out}


results = {"roll_calendar_check": roll_agree, "roll_days_moved_by_data": int(len(RD - RD0))}

# ---------------- A: carry -------------------------------------------------
slope = (cv.C1 - cv.C2) / cv.C2.abs()
for name, lag_sig in [("A_CARRY_daily", slope.shift(1)), ("A_CARRY_monthly", None)]:
    if lag_sig is None:   # decide once a month on the roll day, from the prior close
        pos = pd.Series(np.nan, index=cv.index)
        for d in sorted(RD):
            if d in pos.index:
                i = pos.index.get_loc(d)
                pos.iloc[i] = np.sign(slope.iloc[i - 1])
        pos = pos.ffill().fillna(0)
    else:
        pos = np.sign(lag_sig).fillna(0)
    trades = pos.diff().abs().fillna(0).values
    gross = pos.values * pnl
    cost = trades * SPREAD / 2 + np.where(is_roll & (pos.values != 0), ROLL_COST, 0)
    results.update(perf((gross - cost) / scale, name, cv.index))
results.update(perf(pnl / scale, "BENCH_long_only_rolled", cv.index))
# carry 'long only when backwardated' (flat in contango)
posL = (slope.shift(1) > 0).astype(float)
g = posL.values * pnl - posL.diff().abs().fillna(0).values * SPREAD / 2 - np.where(is_roll & (posL.values > 0), ROLL_COST, 0)
results.update(perf(g / scale, "A_CARRY_long_only_backwardation", cv.index))

# ---------------- B: index-roll front-running (calendar spread) -------------
bd = pd.Series(cv.index, index=cv.index).groupby(cv.index.to_period("M")).cumcount() + 1
spr = (cv.C2 - cv.C1)          # long C2 / short C1 gains when this widens
rows = []
for a_, b_ in [(1, 5), (5, 9), (1, 9), (3, 9), (10, 14)]:
    ch = []
    for per, g_ in spr.groupby(cv.index.to_period("M")):
        bdx = bd.loc[g_.index]
        A, B = g_[bdx == a_], g_[bdx == b_]
        if len(A) and len(B) and not black[cv.index.get_loc(A.index[0])]:
            ch.append((A.index[0], float(B.iloc[0] - A.iloc[0])))
    s = pd.Series(dict(ch))
    for tag, part in (("IS", s[s.index < "2006-01-01"]), ("OOS", s[s.index >= "2006-01-01"])):
        net = part - 2 * SPREAD
        rows.append(dict(window=f"BD{a_}->BD{b_}", part=tag, n=len(part), gross_mean=round(part.mean(), 4),
                         t_gross=round(part.mean() / part.std() * np.sqrt(len(part)), 2),
                         net_mean_after_costs=round(net.mean(), 4)))
results["B_INDEX_ROLL"] = rows

# ---------------- D: expiry drift ------------------------------------------
roll_pos = [cv.index.get_loc(d) for d in sorted(RD) if d in cv.index]
rowsD = []
for k_before in [1, 3, 5]:
    ch = []
    for p in roll_pos:
        if p - 1 - k_before < 0 or black[p - 1]:
            continue
        ch.append((cv.index[p - 1], float(c1[p - 1] - c1[p - 1 - k_before]) / scale[p - 1] if scale[p - 1] else np.nan))
    s = pd.Series(dict(ch)).dropna()
    for tag, part in (("IS", s[s.index < "2006-01-01"]), ("OOS", s[s.index >= "2006-01-01"])):
        rowsD.append(dict(last_days=k_before, part=tag, n=len(part), mean_pct=round(part.mean() * 100, 3),
                          t=round(part.mean() / part.std() * np.sqrt(len(part)), 2)))
results["D_EXPIRY_last_days_long_C1"] = rowsD

# ---------------- E: month-of-year ----------------------------------------
m = pd.DataFrame({"r": pnl / scale, "mon": cv.index.month, "late": cv.index >= "2006-01-01"}).dropna()
mt = m.groupby(["mon", "late"]).r.mean().unstack() * 21 * 100
mt.columns = ["IS_%_per_month", "OOS_%_per_month"]
results["E_SEASONALITY_sign_agreement"] = int((np.sign(mt.iloc[:, 0]) == np.sign(mt.iloc[:, 1])).sum())
results["E_SEASONALITY_corr_IS_OOS"] = round(float(mt.corr().iloc[0, 1]), 3)
mt.round(2).to_csv(os.path.join(OUT, "structure_seasonality.csv"))

# ---------------- C: Brent-WTI spot spread ---------------------------------
sp = raw[["RBRTE", "RWTC"]].dropna()
sp = sp[~((sp.index >= "2020-04-01") & (sp.index <= "2020-05-31"))]
S = sp.RBRTE - sp.RWTC
rowsC = []
for look, zin, zout in [(60, 2.0, 0.5), (60, 2.5, 0.0), (120, 2.0, 0.5), (250, 2.0, 0.5)]:
    mu, sd = S.rolling(look).mean(), S.rolling(look).std()
    z = ((S - mu) / sd).values
    vol = S.diff().rolling(look).std().values
    Sv, idx = S.values, S.index
    tr, i = [], look + 1
    while i < len(S) - 2:
        if np.isfinite(z[i]) and abs(z[i]) >= zin:
            d = -np.sign(z[i])            # z high -> spread too wide -> bet it narrows
            e = i + 1                      # enter one day late
            j = e
            while j < len(S) - 2 and j - e < 20:
                if (d < 0 and z[j] <= zout) or (d > 0 and z[j] >= -zout) or abs(z[j]) > 4.5:
                    break
                j += 1
            x = j + 1                      # exit one day late
            gross = d * (Sv[x] - Sv[e])
            net = gross - 2 * SPREAD - 2 * 0.01 * (idx[x] - idx[e]).days
            tr.append((idx[e], net / (2 * vol[e]) if vol[e] > 0 else np.nan))
            i = x + 1
            continue
        i += 1
    s = pd.Series(dict(tr)).dropna()
    for tag, part in (("IS", s[s.index < "2010-01-01"]), ("OOS", s[s.index >= "2010-01-01"])):
        rowsC.append(dict(lookback=look, z_in=zin, z_out=zout, part=tag, n=len(part),
                          avgR=round(part.mean(), 3), win=round((part > 0).mean(), 3),
                          t=round(part.mean() / part.std() * np.sqrt(len(part)), 2) if len(part) > 2 else None))
results["C_BRENT_WTI_SPREAD"] = rowsC

json.dump(results, open(os.path.join(OUT, "structure.json"), "w"), indent=2, default=str)
pd.set_option("display.width", 200)
for k, v in results.items():
    print(f"\n== {k}")
    if isinstance(v, list):
        print(pd.DataFrame(v).to_string(index=False))
    else:
        print(v)
print("\nmonth-of-year (% per month):\n", mt.round(2).to_string())


# ---------------- F: what carry can do for a $31 account in 3 months ----------
# daily carry returns (out-of-sample years), block-bootstrapped into 63-day futures
posd = np.sign(slope.shift(1)).fillna(0)
cost_d = posd.diff().abs().fillna(0).values * SPREAD / 2 + np.where(is_roll & (posd.values != 0), ROLL_COST, 0)
rd = pd.Series((posd.values * pnl - cost_d) / scale, index=cv.index)
rd = rd[(rd.index >= "2006-01-01")].dropna().values
rng = np.random.default_rng(5)
rowsF = []
for lev in [1, 3, 10, 30, 100]:
    hits = ruin = 0
    finals = []
    for _ in range(20000):
        e = 31.0
        k = 0
        while k < 63:
            st = rng.integers(0, len(rd) - 20)
            for r_ in rd[st:st + 20]:
                e *= max(0.0, 1 + lev * r_)
                k += 1
                if e <= 0 or k >= 63:
                    break
            if e <= 0:
                break
        hits += e >= 10_000
        ruin += e <= 1.0
        finals.append(e)
    rowsF.append(dict(leverage=lev, p_10k=hits / 20000, p_ruin=ruin / 20000,
                      median_after_3m=round(float(np.median(finals)), 2)))
results["F_CARRY_3_MONTHS"] = rowsF
print("\n== F_CARRY_3_MONTHS (start $31, 63 trading days)")
print(pd.DataFrame(rowsF).to_string(index=False))
json.dump(results, open(os.path.join(OUT, "structure.json"), "w"), indent=2, default=str)


# ---------------- G: carry + momentum (the two documented commodity premia) ----
cum = pd.Series(np.cumsum(pnl), index=cv.index)
mom = np.sign(cum - cum.shift(252)).shift(1)
car = np.sign(slope.shift(1))
for name, p in [("G_MOMENTUM_12m", mom), ("G_CARRY_plus_MOMENTUM", (car + mom) / 2)]:
    p = p.fillna(0)
    cst = p.diff().abs().fillna(0).values * SPREAD / 2 + np.where(is_roll & (p.values != 0), ROLL_COST * np.abs(p.values), 0)
    results.update(perf((p.values * pnl - cst) / scale, name, cv.index))
    print(name, results[name])
json.dump(results, open(os.path.join(OUT, "structure.json"), "w"), indent=2, default=str)
