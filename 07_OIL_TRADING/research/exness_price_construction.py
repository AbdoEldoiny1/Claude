"""How Exness builds its USOIL price, and what that means for the carry rule.

intraday_hourly.py found no price jump when the contract changes (H6). The reason, checked here against the EIA
settlements of the first three WTI futures (2019-02 .. 2024-04): the price never sits on one contract. It sits between
contract 1 and contract 2 and slides from one to the other day by day, like a price for delivery about a month ahead
(a constant-maturity price). Such a price does not earn the roll yield: when the curve is in backwardation it drifts
down against the futures a little every day. The carry rule's profit is mostly that roll yield, so on Exness it has to
come through the swap, or it does not come.

1) weight w = (C2 - X) / (C2 - C1): 1 = on contract 1, 0 = on contract 2. X = Exness mid at 14:29 New York, C = EIA
   settlements (14:28-14:30). Only days where C1 and C2 differ by more than 0.75% (otherwise w is mostly noise).
   By trading days to contract 1's last trading day, a straight-line fit, and by period.
2) after the EIA data ends (2024-04 .. 2026-11): on each last trading day log(X / C1) (C1 = Yahoo's front future
   settlement) against Yahoo's reading of log(C2 / C1) (carry_yahoo.py). Same check on 2019-2024 with EIA's exact C2.
3) what a long earns on Exness's price (no swap) against the futures: the rolled front future (EIA, 2019-2024; on
   the day contract 1 changes, the new contract against its own previous settlement) and USO (2024-2026, X at 15:59
   against USO's 16:00 close). Drift per year on all days and on the carry rule's long days, and the carry rule on
   both with the same positions (as carry_final.py / carry_yahoo.py: size min(2, 25% / realized vol), half-spread
   0.035% per unit traded, 0.02% a day held), and on Exness's price for a swap-free account (no swap either way)
   with Exness's own 2024-2026 spread (half-spread 0.01%). Exness's real swap is not in its public data.
4) the swap a long needs to get back what the price leaves out, per barrel per day, at the average backwardation of
   the long days and at today's curve.
5) when in the day the weight moves: each New York hour's Exness return against the curve known before the
   session (2019-2024). A one-step daily shift would show as one hour with a slope near -0.046.
2020-03-15 .. 2020-06-15 (negative prices) is left out.
    python3 exness_price_construction.py [output.json]   (default results/exness_price_construction.json)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "exness_price_construction.json")
HALF, SWAP, TARGET = 0.00035, 0.0002, 0.25
HALF_EXNESS = 0.0001                                                # half of Exness's ~0.02% spread of 2024-2026
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-16"))
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)

files = sorted(glob.glob(os.path.join(DATA, "exness", "days", "*_BID.parquet")))
m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True).sort_values("ts")
ny = pd.DatetimeIndex(m.ts).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
m["mid"] = ((m.bc + m.ac) / 2).values


def daily_at(hh, mm):
    s = (ny.hour == hh) & (ny.minute == mm)
    return pd.Series(m.mid.values[s], index=ny[s].normalize()).groupby(level=0).last()


X14, X16 = daily_at(14, 29), daily_at(15, 59)
eia = pd.read_csv(os.path.join(DATA, "eia", "eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
hol = nymex_holidays("2018-01-01", "2027-12-31").index
td = pd.bdate_range("2018-01-01", "2027-06-30")
td = td[~td.isin(hol)]
LTD = []
for per in pd.period_range("2018-01", "2027-03", freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = td[td < d25]
    LTD.append(prior[-3] if d25 in td else prior[-4])
LTD = pd.DatetimeIndex(LTD)
res = {"data": dict(exness_first=str(X14.index[0].date()), exness_last=str(X14.index[-1].date()),
                    eia_last=str(eia.RCLC1.dropna().index[-1].date()))}

# 1) the weight ------------------------------------------------------------------------------------------------------
d = pd.DataFrame({"x": X14, "c1": eia.RCLC1, "c2": eia.RCLC2, "c3": eia.RCLC3}).dropna()
d = d[(d.c1 > 0) & (d.c2 > 0) & ~((d.index >= SKIP[0]) & (d.index < SKIP[1])) & d.index.isin(td)]
nxt = LTD[LTD.searchsorted(d.index)]
d["to_ltd"] = [td.get_loc(b) - td.get_loc(a) for a, b in zip(d.index, nxt)]
d["w"] = (d.c2 - d.x) / (d.c2 - d.c1)
big = (d.c2 / d.c1 - 1).abs() > 0.0075
D = d[big]
fit = np.polyfit(D.to_ltd, D.w, 1)
res["1_weight_on_contract_1"] = dict(
    days_used=int(len(D)), of_days=int(len(d)),
    median_by_trading_days_to_expiry={int(k): r3(v) for k, v in D.groupby("to_ltd").w.median().items()},
    line=dict(per_trading_day=r3(fit[0]), w_is_0_at_trading_days_before=r3(-fit[1] / fit[0]), w_is_1_at_trading_days_before=r3((1 - fit[1]) / fit[0]),
              residual_sd=r3(np.std(D.w - np.polyval(fit, D.to_ltd)))),
    by_period={f"{a[:4]}_{b[:4]}": {"days": int(len(g)), "line_per_day": r3(np.polyfit(g.to_ltd, g.w, 1)[0]),
                                    "w_is_0_at": r3(-np.polyfit(g.to_ltd, g.w, 1)[1] / np.polyfit(g.to_ltd, g.w, 1)[0])}
               for a, b in (("2019-01-01", "2021-12-31"), ("2022-01-01", "2024-12-31")) for g in [D.loc[a:b]]},
    note="1 = Exness on contract 1, 0 = on contract 2; a contract switch would show as w stepping from 1 to 0 on one day")

# 2) after the EIA data ---------------------------------------------------------------------------------------------
Y = pd.read_csv(os.path.join(RES, "curve_monthly_yahoo.csv"), parse_dates=["last_trading_day"])
cl = pd.read_csv(os.path.join(DATA, "CLF_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
rows = []
for _, y in Y.iterrows():
    L = y.last_trading_day
    if L not in X14.index or L not in cl.index or not np.isfinite(y.reading_pct):
        continue
    e = d.loc[L] if L in d.index else None
    rows.append(dict(ltd=L, x_vs_c1_pct=float(np.log(X14[L] / cl.Close[L]) * 100), yahoo_c2_c1_pct=-float(y.reading_pct),
                     eia_c2_c1_pct=float(np.log(e.c2 / e.c1) * 100) if e is not None else np.nan, weekend=bool(y.weekend_or_holiday)))
R = pd.DataFrame(rows)
chk = {}
for name, g in (("2019_2024_with_EIA_C2", R[R.eia_c2_c1_pct.notna()]), ("2024_2026_with_Yahoo_reading", R[R.ltd > pd.Timestamp("2024-04-05")])):
    col = "eia_c2_c1_pct" if "EIA" in name else "yahoo_c2_c1_pct"
    g = g[~g.weekend] if "Yahoo" in name else g
    if len(g) > 3:
        chk[name] = dict(months=int(len(g)), slope=r3(np.polyfit(g[col], g.x_vs_c1_pct, 1)[0]), corr=r3(g[col].corr(g.x_vs_c1_pct)),
                         note="model: about 1.1 (Exness a little beyond contract 2 on the last trading day); 0 if Exness sat on contract 1")
res["2_check_on_last_trading_days"] = chk

# 3) what a long earns -------------------------------------------------------------------------------------------------
c = eia[["RCLC1", "RCLC2"]].dropna()
c = c[(c > 0).all(axis=1)]
sw = c.index.isin(pd.DatetimeIndex([td[td.get_loc(L) + 1] for L in LTD if L in td and td.get_loc(L) + 1 < len(td)]))
fut = np.log(c.RCLC1 / c.RCLC1.shift(1))
fut[sw] = np.log(c.RCLC1 / c.RCLC2.shift(1))[sw]
with np.errstate(invalid="ignore"):
    xr = np.log(X14.reindex(c.index)).diff()                            # NaN unless Exness has both days
A = pd.DataFrame({"fut": fut, "x": xr, "sig": (c.RCLC1 > c.RCLC2).astype(float).shift(1),
                  "slope_pct": np.log(c.RCLC1 / c.RCLC2).shift(1) * 100}).dropna()
A = A[~((A.index >= SKIP[0]) & (A.index < SKIP[1] + pd.Timedelta(days=5)))]
uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index().Close
ur = np.log(uso / uso.shift(1))
sigY = pd.Series(np.nan, index=uso.index)
closes = uso.index + pd.Timedelta(hours=16)
for ltd, v in zip(Y.last_trading_day, Y.reading_pct):                # known at 18:00 New York on the last trading day
    k = closes.searchsorted(ltd + pd.Timedelta(hours=18), side="right")
    if np.isfinite(v) and k < len(sigY):
        sigY.iloc[k:] = float(v > 0)
B = pd.DataFrame({"fut": ur, "x": np.log(X16.reindex(uso.index)).diff(), "sig": sigY.shift(1)}).dropna().loc["2024-04-24":]
# Yahoo's front future, settlement to settlement like EIA. On the day it changes contract (the day after the last
# trading day) the new contract's own return is taken from its first quote (18:00 on the last trading day) to the
# close; that misses its 14:30-18:00 move of the day before, a small error.
cl["sw"] = cl.index.isin(pd.DatetimeIndex([td[td.get_loc(L) + 1] for L in LTD if L in td and td.get_loc(L) + 1 < len(td)]))
yfut = np.log(cl.Close / cl.Close.shift(1))
yfut[cl.sw] = np.log(cl.Close / cl.Open)[cl.sw]
sigC = sigY.reindex(cl.index).ffill()
C = pd.DataFrame({"fut": yfut, "x": np.log(X14.reindex(cl.index)).diff(), "sig": sigC.shift(1)}).dropna().loc["2024-04-24":]


def drift(F):
    diff = F.x - F.fut
    out = dict(days=int(len(F)), all_days_pct_per_year=r3(diff.mean() * 252 * 100),
               daily_difference_sd_pct=r3(diff.std() * 100), t_long_days=r3(diff[F.sig > 0].mean() / diff[F.sig > 0].std() * np.sqrt((F.sig > 0).sum())),
               long_days=int((F.sig > 0).sum()), long_days_pct_per_year=r3(diff[F.sig > 0].mean() * 252 * 100),
               flat_days_pct_per_year=r3(diff[F.sig == 0].mean() * 252 * 100) if (F.sig == 0).any() else None)
    if "slope_pct" in F:
        out["avg_log_C1_over_C2_on_long_days_pct"] = r3(F.slope_pct[F.sig > 0].mean())
        g = F[F.sig > 0]
        out["drift_vs_slope_on_long_days"] = dict(slope=r3(np.polyfit(g.slope_pct, (g.x - g.fut) * 100, 1)[0]),
                                                  note="daily drift (%) per 1% of log(C1/C2); about -1/21 if the price slides one contract per month")
    return out


def carry(F):
    rv = (F.fut.rolling(20).std() * np.sqrt(252)).shift(1)
    pos = (F.sig * np.minimum(2.0, TARGET / rv.clip(lower=1e-6))).fillna(0.0)
    cost = (pos - pos.shift(1).fillna(0.0)).abs() * HALF + pos * SWAP
    allp = np.minimum(2.0, TARGET / rv.clip(lower=1e-6)).fillna(0.0)      # always long, same sizing
    acost = (allp - allp.shift(1).fillna(0.0)).abs() * HALF + allp * SWAP
    sf = (pos - pos.shift(1).fillna(0.0)).abs() * HALF_EXNESS        # swap-free account, Exness's own spread
    asf = (allp - allp.shift(1).fillna(0.0)).abs() * HALF_EXNESS
    out = {}
    for k, label, ps, cs in (("fut", "carry_on_futures", pos, cost), ("fut", "always_long_on_futures", allp, acost),
                             ("x", "carry_on_exness_price", pos, cost), ("x", "always_long_on_exness_price", allp, acost),
                             ("x", "carry_on_exness_price_swap_free_exness_spread", pos, sf),
                             ("x", "always_long_on_exness_price_swap_free_exness_spread", allp, asf)):
        p = (ps * (np.exp(F[k]) - 1) - cs).iloc[20:]
        eq = (1 + p).cumprod()
        out[label] = dict(sharpe=r3(p.mean() / p.std() * np.sqrt(252)), ann_return_pct=r3(p.mean() * 252 * 100),
                          total_pct=r3((eq.iloc[-1] - 1) * 100), maxdd_pct=r3((eq / eq.cummax() - 1).min() * 100))
    out["price_change_over_the_period_pct"] = dict(futures=r3((np.exp(F.fut.iloc[20:].sum()) - 1) * 100), exness=r3((np.exp(F.x.iloc[20:].sum()) - 1) * 100))
    return out


res["3_long_on_exness_vs_futures"] = {
    "2019_2024_vs_rolled_future_EIA": dict(drift_exness_minus_future=drift(A), strategies=carry(A)),
    "2024_2026_vs_Yahoo_front_future_rolled": dict(drift_exness_minus_future=drift(C), strategies=carry(C)),
    "2024_2026_vs_USO": dict(drift_exness_minus_future=drift(B), strategies=carry(B),
                             note="USO holds several contract months and charges fees, so this is the rougher comparison"),
}

# 4) the swap a long needs -------------------------------------------------------------------------------------------
g = A[A.sig > 0]
per_day = -(g.x - g.fut).mean()                                     # fraction of the price per trading day
res["4_swap_needed_by_a_long"] = dict(
    avg_on_long_days_2019_2024_pct_of_price_per_trading_day=r3(per_day * 100),
    same_per_calendar_day_pct=r3(per_day * 252 / 365 * 100),
    avg_log_C1_over_C2_on_those_days_pct=r3(g.slope_pct.mean()),
    rule_of_thumb="per calendar day, about (contract 1 - contract 2) / 30 per barrel; with C1 - C2 = 1.16$ that is about 0.039$ "
                  "a barrel a day (39 points of 0.001$). A swap long below that keeps part of the roll yield from you; a negative one keeps all of it")
# 5) when in the day the weight moves ------------------------------------------------------------------------------------
# If the slide happened in one step a day (say at the daily reopen), that minute would drop by about 0.046 x log(C1/C2)
# in backwardation, a small edge for whoever knows the minute. Each New York hour's return (Exness mid, minute to
# minute, the reopen gap counted in the hour it lands in) against the curve known before the session, 2019-2024.
lm = np.log(m.mid.values)
hr = pd.DataFrame({"r": np.diff(lm), "hour": ny.hour[1:], "day": (ny[1:] + pd.Timedelta(hours=6)).normalize()})
c = eia[["RCLC1", "RCLC2"]].dropna()
c = c[(c > 5).all(axis=1)]
s_known = np.log(c.RCLC1 / c.RCLC2).shift(1)
hr["s"] = s_known.reindex(hr.day).values
hr = hr[np.isfinite(hr.s) & ~((hr.day >= SKIP[0]) & (hr.day < SKIP[1]))]
by = hr.groupby(["day", "hour"]).r.sum().unstack()
sd = hr.groupby("day").s.first()
days = by.index[by.index.isin(td)]
to = pd.Series([td.get_loc(n) - td.get_loc(d) for d, n in zip(days, LTD[LTD.searchsorted(days)])], index=days)
groups = {"all_days": by.index, "inside_the_slide_4_to_22_days_before": to.index[(to >= 4) & (to <= 22)],
          "last_0_to_2_days_no_slide": to.index[to <= 2]}
inside = groups["inside_the_slide_4_to_22_days_before"]
groups["inside_2019_2021"], groups["inside_2022_2024"] = inside[inside < "2022-01-01"], inside[inside >= "2022-01-01"]


def slope(y):
    y = y.dropna()
    if len(y) < 30:
        return None
    x = sd.reindex(y.index)
    b, a = np.polyfit(x, y, 1)
    se = np.sqrt((y - a - b * x).var() / ((len(x) - 1) * x.var()))
    return dict(slope=r3(b), t=r3(b / se), n=int(len(y)))


slopes = {f"{h:02d}": {g: slope(by[h].reindex(ix)) for g, ix in groups.items()} for h in by.columns}
day_tot = hr.groupby("day").r.sum()
res["5_when_the_weight_moves"] = dict(
    days=int(len(sd)), by_new_york_hour=slopes,
    whole_session_slope=r3(np.polyfit(sd.reindex(day_tot.index), day_tot, 1)[0]),
    expected_if_in_one_step="about -0.046 in one hour, on the days inside the slide only, and about 0 in the other hours",
    reading="no hour shows it. The largest, 04:00 New York (-0.05, t -2.6), is mostly on the last days before expiry, "
            "when the weight does not move (-0.15 there), weaker inside the slide (-0.04, t -1.8) and of opposite sign "
            "inside the slide in 2019-21 and 2022-24; a rule of the price feed would not flip. Noise among 24 hours. The "
            "weight slides through the day, not in one step, so there is nothing to catch at the reopen or at any other "
            "minute (a minute-by-minute scan of the same data agrees: the largest single-minute slope is -0.018, with "
            "positive ones as large)")
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
