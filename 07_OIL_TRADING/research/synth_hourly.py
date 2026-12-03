"""Realistic SYNTHETIC hourly BID/ASK candles of a WTI CFD, to test intraday_hourly.py before the real data arrives.

- Daily moves: real rolled WTI returns (EIA C1/C2) to 2024-04, random after.
- Hours: a Brownian bridge between the 14:30 New York settlements; quiet when the market is shut.
- Sessions like CME Globex: Sunday 18:00 -> Friday 17:00 New York, daily break 17:00-18:00, holiday sessions removed.
- Roll: the CFD jumps from the expiring contract to the next one at 18:00 New York, 4 trading days before the
  last trading day (gap = real C2/C1 - 1 that day; random after 2024-04).
- Planted effects (the test must find these and nothing else):
    +0.25% on every pre-holiday day (settle P-1 -> settle P), +0.06% inside every 10:00 New York bar.
- Spreads: 0.05% New York day, 0.08% night, 0.20% at the 18:00 reopen.
Writes <out>/LIGHTCMDUSD_H1.parquet with ts in UTC, like duka_hourly.py, and <out>/truth_rolls.csv.
Options (environment): ROLL_K=4 (roll that many trading days before the last trading day), ROLL_UTC=0 (roll at that
UTC hour instead of 18:00 New York, i.e. inside a bar), NO_ROLL_GAP=1 (an adjusted CFD with no roll gaps),
PLANT_EIA=1 (after the Wednesday 10:30 report the price keeps going in the direction of the 10:00 bar: +0.15% by 14:00),
PLANT_MOMO=1 (intraday momentum: the 13:00 bar repeats 30% of the 09:00 bar's move).
    python3 synth_hourly.py /tmp/synth && python3 intraday_hourly.py /tmp/synth /tmp/synth/out.json
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "synth"
rng = np.random.default_rng(7)
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
NY = "America/New_York"

hol = nymex_holidays("2017-11-01", "2027-01-31").index
tdays = pd.bdate_range("2017-11-01", "2026-12-31")
tdays = tdays[~tdays.isin(hol)]

raw = pd.read_csv(f"{DATA}/eia/eia_curve_spot.csv", index_col=0, parse_dates=True).sort_index()
cv = raw[["RCLC1", "RCLC2"]].dropna()
cv.columns = ["C1", "C2"]
ltd = []
for per in pd.period_range("2017-12", "2026-12", freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = tdays[tdays < d25]
    ltd.append(prior[-3] if d25 in tdays else prior[-4])
with np.errstate(all="ignore"):
    r_eia = np.log(cv.C1 / cv.C1.shift(1))
    rd = cv.index[cv.index.searchsorted([d + pd.Timedelta(days=1) for d in ltd]).clip(0, len(cv) - 1)]
    r_eia[rd] = np.log(cv.C1 / cv.C2.shift(1))[rd]                   # undo the EIA front-month switch
R = pd.Series(rng.normal(0, 0.02, len(tdays)), index=tdays)
common = R.index.intersection(r_eia.index[r_eia.index <= "2024-04-05"])
R[common] = r_eia[common].clip(-0.15, 0.15).fillna(0)
blk = (R.index >= "2020-03-15") & (R.index <= "2020-06-15")
R[blk] = rng.normal(0, 0.03, blk.sum())
pre = pre_holiday_days(tdays).index
R[R.index.isin(pre)] += 0.0025                                       # planted pre-holiday effect

# settlement points and calendar-hour grid
set_t = (tdays + pd.Timedelta(hours=14, minutes=30)).tz_localize(NY)
L = np.cumsum(R.values) + np.log(60.0)
grid = pd.date_range(pd.Timestamp("2017-12-01", tz=NY), pd.Timestamp("2026-12-01", tz=NY), freq="h")
loc = grid.tz_convert(NY)
hr, dow = loc.hour, loc.dayofweek
sess_day = (loc.tz_localize(None) + pd.Timedelta(hours=6)).normalize()
is_open = (dow < 5) | ((dow == 6) & (hr >= 18))
is_open &= ~((dow == 4) & (hr >= 17)) & (hr != 17)
is_open &= sess_day.isin(tdays)                                      # holiday sessions shut
sec = lambda x: x.tz_convert("UTC").tz_localize(None).values.astype("datetime64[s]").astype(np.int64)
gs, ss = sec(grid), sec(set_t)
base = np.interp(gs, ss, L)
step = rng.normal(0, 1, len(grid)) * np.where(np.r_[False, is_open[:-1]], 0.0028, 0.0004)   # move from t-1 to t
W = np.cumsum(step)
bridge = W - np.interp(gs, gs[np.searchsorted(gs, ss).clip(0, len(gs) - 1)], W[np.searchsorted(gs, ss).clip(0, len(gs) - 1)])
X = base + bridge
if os.environ.get("PLANT_MOMO"):                                     # the 13:00 bar repeats 30% of the 09:00 bar's move
    pos_m = {t: i for i, t in enumerate(loc.tz_localize(None))}
    for d in tdays:
        i9, i10, i14 = (pos_m.get(d + pd.Timedelta(hours=x)) for x in (9, 10, 14))
        if None not in (i9, i10, i14):
            X[i14:] += 0.3 * (X[i10] - X[i9])
if os.environ.get("PLANT_EIA"):                                      # follow the EIA reaction: +0.15% by 14:00
    from pandas.tseries.holiday import USFederalHolidayCalendar
    fed = USFederalHolidayCalendar().holidays("2017-01-01", "2027-12-31")
    moved = {(d - pd.Timedelta(days=d.dayofweek)).normalize() for d in fed if d.dayofweek <= 2}
    pos = {t: i for i, t in enumerate(loc.tz_localize(None))}
    for d in tdays[tdays.dayofweek == 2]:
        if (d - pd.Timedelta(days=2)).normalize() in moved:
            continue
        ii = [pos.get(d + pd.Timedelta(hours=x)) for x in (10, 11, 12, 13, 14)]
        if None in ii:
            continue
        s_ = np.sign(X[ii[1]] - X[ii[0]])
        for i_ in ii[2:]:
            X[i_:] += s_ * 0.0005

# roll gaps
roll_log = []
for Ld in ltd:
    p = tdays.get_loc(Ld)
    d = tdays[p - int(os.environ.get("ROLL_K", "4"))]
    tau = pd.Timestamp(d.year, d.month, d.day, 18, tz=NY)
    if os.environ.get("ROLL_UTC"):                                   # roll at a fixed UTC hour instead (DST moves it in NY)
        tau = pd.Timestamp(d.year, d.month, d.day, int(os.environ["ROLL_UTC"]), tz="UTC").tz_convert(NY)
    if d <= pd.Timestamp("2024-04-05") and d in cv.index:
        g = np.log(cv.C2[d] / cv.C1[d]) + rng.normal(0, 0.0002)
    else:
        g = rng.normal(0.0, 0.008)
    i = np.searchsorted(gs, sec(pd.DatetimeIndex([tau]))[0])
    while i < len(grid) and not is_open[i]:
        i += 1
    if i < len(grid):
        X[i:] += 0.0 if os.environ.get("NO_ROLL_GAP") else g
        roll_log.append((grid[i], Ld, g))

# hour bars (open = level at the hour, close = level one hour later) + planted 10:00 effect
mo = np.exp(X[:-1])
mc = np.exp(X[1:] + np.where(hr[:-1] == 10, 0.0006, 0.0))
o = is_open[:-1]
spr = np.where(hr[:-1] == 18, 0.0020, np.where((hr[:-1] >= 8) & (hr[:-1] < 17), 0.0005, 0.0008))[o]
mo, mc = mo[o], mc[o]
hi = np.maximum(mo, mc) * (1 + np.abs(rng.normal(0, 0.001, len(mo))))
lo = np.minimum(mo, mc) * (1 - np.abs(rng.normal(0, 0.001, len(mo))))
df = pd.DataFrame({"ts": grid[:-1][o].tz_convert("UTC").tz_localize(None)})
for side, sgn in (("b", -1), ("a", 1)):
    for k, v in (("o", mo), ("c", mc), ("l", lo), ("h", hi)):
        df[side + k] = v * (1 + sgn * spr / 2)
    df[side + "v"] = 1.0
os.makedirs(OUT, exist_ok=True)
df.to_parquet(os.path.join(OUT, "LIGHTCMDUSD_H1.parquet"), index=False)
pd.DataFrame(roll_log, columns=["roll_bar_NY", "ltd", "gap_log"]).to_csv(os.path.join(OUT, "truth_rolls.csv"), index=False)
print(len(df), "bars", df.ts.min(), df.ts.max(), "| rolls planted:", len(roll_log), "| pre-holiday days:", len(pre))
