"""Polite, targeted Dukascopy download: only the days the intraday tests need, one request every few seconds.

Days (2018-01 .. 2026-11, UTC day files):
  - every pre-holiday trading day P and the trading day before it (P-1): BID only
  - a matched control: P-5 and P-6 trading days (same weekday one week earlier): BID only
  - every Wednesday (EIA crude inventory report at 10:30 New York): BID and ASK (spreads widen at the release)
Stops at the first HTTP 429 (rate limit) and exits with code 3; everything fetched so far stays cached.
Files: <out>/YYYY-MM-DD_BID.parquet (and _ASK), default data/duka/days (kept out of git). Read by intraday_targeted.py.
    PAUSE=4 python3 duka_targeted.py [out folder]        (DRY=1 only counts the files)
"""
import datetime as dt
import lzma
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

INST, PAUSE, SCALE = "LIGHTCMDUSD", float(os.environ.get("PAUSE", "4")), 1000.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "duka", "days")
os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(dt.datetime.now().strftime("%m-%d %H:%M:%S"), *a, flush=True)

hol = nymex_holidays("2017-12-01", "2026-12-31").index
tdays = pd.bdate_range("2017-12-01", "2026-11-30")
tdays = tdays[~tdays.isin(hol)]
pre = pre_holiday_days(tdays).index
jobs = []
for p in pre:
    i = tdays.get_loc(p)
    for k in (0, 1, 5, 6):
        if i - k >= 0:
            jobs.append((tdays[i - k].date(), ("BID",)))
for w in tdays[tdays.dayofweek == 2]:
    jobs.append((w.date(), ("BID", "ASK")))
jobs = sorted({(d, s) for d, sides in jobs for s in sides if d >= dt.date(2018, 1, 1)}, reverse=True)
log(len(jobs), "files to fetch (before cache)")
if os.environ.get("DRY"):
    sys.exit(0)


def path(d, side):
    return os.path.join(OUT, f"{d.isoformat()}_{side}")


S = requests.Session()
done = 0
for d, side in jobs:
    p = path(d, side)
    if os.path.exists(p + ".parquet") or os.path.exists(p + ".none"):
        continue
    u = f"https://datafeed.dukascopy.com/datafeed/{INST}/{d.year}/{d.month - 1:02d}/{d.day:02d}/{side}_candles_min_1.bi5"
    try:
        r = S.get(u, timeout=45)
    except Exception as e:
        log("network error, stopping:", type(e).__name__)
        sys.exit(4)
    time.sleep(PAUSE)
    if r.status_code == 429:
        log("429 rate limit, stopping politely; fetched", done)
        sys.exit(3)
    if r.status_code == 404 or not r.content:
        open(p + ".none", "w").close()
        continue
    if r.status_code != 200:
        log("status", r.status_code, "stopping")
        sys.exit(5)
    raw = lzma.decompress(r.content)
    a = np.frombuffer(raw, dtype=">u4").reshape(-1, 6)
    v = np.frombuffer(raw, dtype=">f4").reshape(-1, 6)[:, 5].astype(np.float32)
    ts = np.datetime64(d.isoformat()) + a[:, 0].astype(np.int64).astype("timedelta64[s]")
    x = side[0].lower()
    pd.DataFrame({"ts": ts, x + "o": (a[:, 1] / SCALE).astype("float32"), x + "c": (a[:, 2] / SCALE).astype("float32"),
                  x + "l": (a[:, 3] / SCALE).astype("float32"), x + "h": (a[:, 4] / SCALE).astype("float32"),
                  x + "v": v}).to_parquet(p + ".parquet", index=False)
    done += 1
    if done % 50 == 0:
        log(done, "fetched, now at", d, side)
log("DONE", done, "fetched")
