"""Carry on 2024-04 .. 2026-11 with the WTI curve read from Yahoo's daily CL=F (no Dukascopy data needed).

The carry rule (carry_final.py): long WTI while the front future is above the second (backwardation), flat otherwise.
EIA stopped publishing futures prices in April 2024, so the rule has never been tested after that. Reading used here,
once a month: Yahoo's daily CL=F is the front contract and moves to the next one the session after the last trading
day (LTD). So Close(LTD) is the expiring contract's last settlement (14:30 New York) and Open(LTD+1) is the next
contract's first price, at the 18:00 reopen that evening:
    reading = log(Close(LTD) / Open(LTD+1))  ~  log(C1 / C2) on the LTD   (> 0 = backwardation = long)
plus the next contract's own move from 14:30 to 18:00, or over the whole weekend when the LTD is a Friday.
1) check against the real curve (EIA C1/C2 on the LTD), 2006-2024: correlation, sign agreement by size, weekend LTDs
   apart; and the strategy with this reading next to the real curve read on the same day and the real daily rule.
2) 2024-04 .. 2026-11, months the rule has never seen: the carry strategy with this reading; always-long and USO as
   benchmarks. Cross-check from 2024-07 (when the hourly data starts): Yahoo's HOURLY CL=F often moves to the next
   contract 1-3 sessions before the LTD, and on those days the daily close (14:30 settlement) vs the hourly price
   around 14:30 is a same-moment reading of log(C1 / C2), with no weekend in it (used where it is over 0.4%).
P&L, sizing and costs as carry_final.py / carry_oos.py: USO daily, size min(2, 25% / realized vol), half-spread 0.035%
per unit traded, swap 0.02% per day held. The reading is known at 18:00 New York on the LTD, after USO's 16:00 close,
so the position changes at the next USO close.
    python3 carry_yahoo.py [output.json]     (default results/carry_yahoo.json; the monthly readings go to
                                              results/curve_monthly_yahoo.csv)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "carry_yahoo.json")
HALF_SPREAD, SWAP_DAY, TARGET = 0.00035, 0.0002, 0.25

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
r = uso.Close.pct_change()
rv = (r.rolling(20).std() * np.sqrt(252)).shift(1)
eia = pd.read_csv(os.path.join(DATA, "eia", "eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
back = (eia.RCLC1 - eia.RCLC2).reindex(r.index).ffill(limit=5)
true_daily = (back > 0).astype(float).where(back.notna()).shift(1)  # the real rule: yesterday's curve
d = pd.read_csv(os.path.join(DATA, "CLF_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()

# hourly same-moment reading (2024-07 ..): daily close vs the 14:00 bar's midpoint, which stands for 14:30
h = pd.read_csv(os.path.join(DATA, "CLF_1h.csv"))
h["ts"] = pd.to_datetime(h.Datetime, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
h = h.set_index("ts").sort_index()
b14 = h[h.index.hour == 14]
p1430 = (b14.Open + b14.Close) / 2
p1430.index = p1430.index.normalize()
same_moment = (np.log(d.Close / p1430.reindex(d.index)) * 100).dropna()

hol = nymex_holidays("1999-01-01", "2027-12-31").index
bd = pd.bdate_range("1999-01-01", "2027-12-31")
bd = bd[~bd.isin(hol)]
rows = []
for per in pd.period_range("2000-10", "2026-11", freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = bd[bd < d25]
    ltd = prior[-3] if d25 in bd else prior[-4]
    i = bd.get_loc(ltd)
    nxt = bd[i + 1]
    a = np.log(d.Close[ltd] / d.Open[nxt]) * 100 if ltd in d.index and nxt in d.index else np.nan
    truth = np.log(eia.RCLC1.get(ltd, np.nan) / eia.RCLC2.get(ltd, np.nan)) * 100
    hb = same_moment.reindex([bd[i - 1], bd[i - 2]]).dropna()
    rows.append(dict(month=str(per), last_trading_day=ltd, reading_pct=a, eia_truth_pct=truth,
                     weekend_or_holiday=(nxt - ltd).days > 1, hourly_same_moment_pct=hb.mean() if len(hb) else np.nan))
M = pd.DataFrame(rows)
res = {}

# 1) the reading against the real curve ---------------------------------------------------------------------------
v = M[(M.last_trading_day >= "2006-01-01")].dropna(subset=["reading_pct", "eia_truth_pct"])
agree = lambda x: round(float((np.sign(x.reading_pct) == np.sign(x.eia_truth_pct)).mean()), 3)
chk = dict(months=int(len(v)), correlation=round(float(v.reading_pct.corr(v.eia_truth_pct)), 3), sign_agreement=agree(v),
           median_abs_error_pct=round(float((v.reading_pct - v.eia_truth_pct).abs().median()), 3),
           real_curve_backwardation_share=round(float((v.eia_truth_pct > 0).mean()), 2))
chk["by_size"] = {f"reading_at_least_{t}pct": dict(months=int((v.reading_pct.abs() >= t).sum()), sign_agreement=agree(v[v.reading_pct.abs() >= t]))
                  for t in (0.2, 0.4, 0.6, 1.0)}
chk["by_size"]["reading_under_0.4pct"] = dict(months=int((v.reading_pct.abs() < 0.4).sum()), sign_agreement=agree(v[v.reading_pct.abs() < 0.4]))
for name, g in v.groupby("weekend_or_holiday"):
    chk["weekend_or_holiday_after_LTD" if name else "next_evening"] = dict(
        months=int(len(g)), sign_agreement=agree(g), median_abs_error_pct=round(float((g.reading_pct - g.eia_truth_pct).abs().median()), 3),
        big_misses_over_1pct=int(((g.reading_pct - g.eia_truth_pct).abs() > 1).sum()))
res["reading_vs_real_curve_2006_2024"] = chk

closes = r.index + pd.Timedelta(hours=16)                           # USO closes at 16:00 New York


def monthly(values, skip=None):
    """Step series on USO dates: each month's reading from the first USO close after 18:00 on its LTD, used the next day.
    skip: months whose reading is not used (the previous month's position is kept)."""
    s = pd.Series(np.nan, index=r.index)
    for j, (ltd, val) in enumerate(zip(M.last_trading_day, values)):
        if not np.isfinite(val) or (skip is not None and skip[j]):
            continue
        k = closes.searchsorted(ltd + pd.Timedelta(hours=18), side="right")
        if k < len(s):
            s.iloc[k:] = float(val > 0)
    return s.shift(1)


def run(s):
    pos = (s * np.minimum(2.0, TARGET / rv.clip(lower=1e-6))).fillna(0.0)
    prev = pos.shift(1).fillna(0.0)
    return pos * r - (pos - prev).abs() * HALF_SPREAD - pos.abs() * SWAP_DAY


def stats(x):
    x = x.dropna()
    if len(x) < 20:
        return None
    eq = (1 + x).cumprod()
    return dict(days=int(len(x)), total_return=round(float(eq.iloc[-1] - 1), 3), ann_return=round(float(x.mean() * 252), 4),
                ann_vol=round(float(x.std() * np.sqrt(252)), 4), sharpe=round(float(x.mean() / x.std() * np.sqrt(252)), 2),
                t=round(float(x.mean() / x.std() * np.sqrt(len(x))), 2), maxdd=round(float((eq / eq.cummax() - 1).min()), 3),
                in_market=round(float((x.abs() > 1e-12).mean()), 2))


eia_end = eia.RCLC2.dropna().index[-1]
P1 = (pd.Timestamp("2006-05-01"), eia_end)
first_fresh = M[M.last_trading_day > eia_end].last_trading_day.iloc[0]
P2 = (r.index[closes.searchsorted(first_fresh + pd.Timedelta(hours=18), side="right") + 1], r.index[-1])
res["periods"] = dict(check=[str(P1[0].date()), str(P1[1].date())], fresh=[str(P2[0].date()), str(P2[1].date())])

weekend = M.weekend_or_holiday.values
combo = np.where(M.hourly_same_moment_pct.abs() >= 0.4, M.hourly_same_moment_pct, M.reading_pct)
sig = {"daily_EIA (the real rule)": true_daily,
       "monthly_EIA (real curve on the LTD, same timing as the reading)": monthly(M.eia_truth_pct.values),
       "monthly_Yahoo (this reading)": monthly(M.reading_pct.values),
       "monthly_Yahoo, weekend readings not used": monthly(M.reading_pct.values, skip=weekend),
       "monthly_Yahoo, hourly same-moment reading first": monthly(combo),
       "always_long": pd.Series(1.0, index=r.index)}
for k, s in sig.items():
    x = run(s)
    no_fresh = "EIA" in k
    res[k] = dict(check_2006_2024=stats(x.loc[P1[0]:P1[1]]),
                  fresh_2024_2026=None if no_fresh else stats(x.loc[P2[0]:P2[1]]),
                  fresh_2024_2025=None if no_fresh else stats(x.loc[P2[0]:"2025-12-31"]),
                  fresh_2026=None if no_fresh else stats(x.loc["2026-01-01":P2[1]]),
                  long_share_fresh=None if no_fresh else round(float(s.loc[P2[0]:P2[1]].fillna(0).mean()), 2))
res["USO_buy_and_hold_1x"] = dict(check_2006_2024=stats(r.loc[P1[0]:P1[1]]), fresh_2024_2026=stats(r.loc[P2[0]:P2[1]]),
                                  fresh_2024_2025=stats(r.loc[P2[0]:"2025-12-31"]), fresh_2026=stats(r.loc["2026-01-01":P2[1]]))
# 3) where the reading loses next to the real curve, and would a dead zone around 0 help? -------------------------
sharpe = lambda x: round(float(x.dropna().mean() / x.dropna().std() * np.sqrt(252)), 2)
kk = closes.searchsorted(M.last_trading_day + pd.Timedelta(hours=18), side="right").clip(0, len(r) - 1)
M["next_month_USO_pct"] = np.r_[(uso.Close.values[kk[1:]] / uso.Close.values[kk[:-1]] - 1) * 100, np.nan]
dis = M[(M.last_trading_day >= "2006-01-01")].dropna(subset=["reading_pct", "eia_truth_pct"])
dis = dis[np.sign(dis.reading_pct) != np.sign(dis.eia_truth_pct)]
w = dis.loc[dis.next_month_USO_pct.idxmin()]
res["misreadings_2006_2024"] = dict(
    months=int(len(dis)), read_long_but_real_curve_contango=int((dis.reading_pct > 0).sum()),
    read_flat_but_real_curve_backwardation=int((dis.reading_pct <= 0).sum()),
    USO_next_month_mean_pct_when_wrongly_long=round(float(dis[dis.reading_pct > 0].next_month_USO_pct.mean()), 2),
    worst=dict(month=w.month, reading_pct=round(float(w.reading_pct), 2), real_pct=round(float(w.eia_truth_pct), 2),
               USO_next_month_pct=round(float(w.next_month_USO_pct), 1)))
crash = pd.Series((r.index > "2020-02-20") & (r.index <= "2020-03-23"), index=r.index)    # the month after the 2020-02 LTD
with np.errstate(invalid="ignore"):
    bp = (np.log(eia.RCLC1 / eia.RCLC2) * 100).reindex(r.index).ffill(limit=5)
dz = {}
for th in (0.0, 0.25, 0.5):
    for name, x in (("EIA_daily (the real rule)", run((bp > th).astype(float).where(bp.notna()).shift(1))),
                    ("EIA_monthly", run(monthly(M.eia_truth_pct.values - th))), ("Yahoo_monthly", run(monthly(M.reading_pct.values - th)))):
        y = x.loc["2016-01-01":P1[1]]
        dz.setdefault(name, {})[f"long_if_over_{th}pct"] = dict(
            y2006_2015=sharpe(x.loc["2006-05-01":"2015-12-31"]), y2016_2024=sharpe(y), y2016_2024_without_Mar2020=sharpe(y[~crash[y.index]]),
            fresh_2024_2026=None if "EIA" in name else sharpe(x.loc[P2[0]:P2[1]]))
res["dead_zone_and_march_2020"] = dz

F = M[M.last_trading_day > eia_end]
res["fresh_months"] = dict(months=int(len(F)), backwardation=int((F.reading_pct > 0).sum()), contango=int((F.reading_pct <= 0).sum()),
                           contango_months=F[F.reading_pct <= 0].month.tolist(),
                           hourly_vs_daily_reading_sign_agreement_where_both_over_0_4=round(float(
                               (lambda z: (np.sign(z.reading_pct) == np.sign(z.hourly_same_moment_pct)).mean())(
                                   F[(F.reading_pct.abs() >= 0.4) & (F.hourly_same_moment_pct.abs() >= 0.4)])), 2))
os.makedirs(OUT, exist_ok=True)
M.assign(last_trading_day=M.last_trading_day.dt.date).round(3).to_csv(os.path.join(OUT, "curve_monthly_yahoo.csv"), index=False)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps(res["reading_vs_real_curve_2006_2024"]))
print(res["periods"], res["fresh_months"])
for k, v in res.items():
    if not isinstance(v, dict) or "check_2006_2024" not in v:
        continue
    a, b, c, e = v["check_2006_2024"], v.get("fresh_2024_2026"), v.get("fresh_2024_2025"), v.get("fresh_2026")
    f = lambda s: "-" if not s else f"sh={s['sharpe']:+.2f} tot={s['total_return']:+.2f} dd={s['maxdd']:.2f}"
    print(f"{k:52s} 2006-24 {f(a)} | 2024-26 {f(b)} | 24-25 {f(c)} | 2026 {f(e)} | long={v.get('long_share_fresh')}")
print(res["misreadings_2006_2024"])
for k, v in res["dead_zone_and_march_2020"].items():
    print(k, v)
print(F.assign(last_trading_day=F.last_trading_day.dt.date).round(2).to_string(index=False))
