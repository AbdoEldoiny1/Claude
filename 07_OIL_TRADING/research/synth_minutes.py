"""SYNTHETIC 1-minute BID/ASK candles for the days duka_targeted.py fetches, to test intraday_targeted.py first.

Same files as the real download: <out>/YYYY-MM-DD_BID.parquet (and _ASK on Wednesdays), UTC day files, columns
ts, bo, bc, bl, bh, bv (ao, ... for ASK); minutes when the market is shut are flat with zero volume.
Sessions like CME Globex (Sunday 18:00 -> Friday 17:00 New York, break 17:00-18:00, NYMEX holidays shut).
Planted effects (the test must find these, and nothing in its controls):
  - EIA: on report Wednesdays a jump at 10:30 New York, then 30% more in the same direction from 10:35 to 11:00;
  - pre-holiday: +0.40% spread over 09:00 -> 14:25 of the pre-holiday session.
Spreads: 0.30% at 10:29-10:33 on report Wednesdays, 0.04% New York day, 0.08% otherwise.
    python3 synth_minutes.py <out folder>
"""
import os
import sys

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "synth_minutes"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(3)
hol = nymex_holidays("2017-01-01", "2027-12-31").index
tdays = pd.bdate_range("2017-12-01", "2026-11-30")
tdays = tdays[~tdays.isin(hol)]
pre = pre_holiday_days(tdays).index

t = pd.date_range("2017-12-20", "2026-12-01", freq="min", tz="UTC")
ny = t.tz_convert("America/New_York").tz_localize(None)
hr, mi, dow = ny.hour.values, ny.minute.values, ny.dayofweek.values
sess = (ny + pd.Timedelta(hours=6)).normalize()
is_open = ~((dow == 5) | ((dow == 6) & (hr < 18)) | ((dow == 4) & (hr >= 17)) | (hr == 17)) & ~sess.isin(hol)
busy = (hr >= 8) & (hr < 15)
r = rng.normal(0, 1, len(t)) * np.where(is_open, np.where(busy, 0.0006, 0.0003), 0.0)

day = ny.normalize()
fed = USFederalHolidayCalendar().holidays("2017-01-01", "2027-12-31")
monday = lambda d: (d - pd.Timedelta(days=d.dayofweek)).normalize()
moved = {monday(d) for d in fed if d.dayofweek <= 2}
report_days = pd.DatetimeIndex([d for d in tdays if d.dayofweek == 2 and monday(d) not in moved])
hhmm = hr * 100 + mi
is_report = day.isin(report_days)
jump_at = np.flatnonzero(is_report & (hhmm == 1030)) + 1          # r[i] moves the price from minute i-1 to i:
J = rng.normal(0, 0.004, len(jump_at))                               # the jump lands inside the 10:30 candle
r[jump_at] += J
for k, j in enumerate(jump_at):
    r[j + 5:j + 30] += 0.3 * J[k] / 25                                # 10:35 -> 11:00, same direction
in_pre = day.isin(pre) & (hhmm >= 900) & (hhmm < 1425)
r[in_pre] += 0.004 / 325                                             # +0.40% over the pre-holiday daytime
X = np.log(60.0) + np.cumsum(r)
spr = np.where(busy, 0.0004, 0.0008)
spr = np.where(is_report & (hhmm >= 1029) & (hhmm <= 1033), 0.0030, spr)

jobs = []
for p in pre:
    i = tdays.get_loc(p)
    jobs += [(tdays[i - k], ("BID",)) for k in (0, 1, 5, 6) if i - k >= 0]
jobs += [(w, ("BID", "ASK")) for w in tdays[tdays.dayofweek == 2]]
jobs = sorted({(d, s) for d, sides in jobs for s in sides if d >= pd.Timestamp("2018-01-01")})
utc_day = t.tz_localize(None).normalize()
o = np.exp(X)
c = np.r_[o[1:], o[-1]]
v = is_open.astype(float)
for d, side in jobs:
    m = np.flatnonzero(utc_day == d)
    if len(m) == 0:
        continue
    sgn = -1 if side == "BID" else 1
    f = 1 + sgn * spr[m] / 2
    x = side[0].lower()
    pd.DataFrame({"ts": t[m].tz_localize(None), x + "o": (o[m] * f).astype("float32"), x + "c": (c[m] * f).astype("float32"),
                  x + "l": (np.minimum(o[m], c[m]) * f).astype("float32"), x + "h": (np.maximum(o[m], c[m]) * f).astype("float32"),
                  x + "v": v[m].astype("float32")}).to_parquet(os.path.join(OUT, f"{d.date()}_{side}.parquet"), index=False)
print(len(jobs), "files;", len(report_days), "report Wednesdays;", int(in_pre.sum() / 325), "pre-holiday days")
