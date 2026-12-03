"""Polite Dukascopy download of HOURLY and DAILY candles (BID+ASK) for the WTI CFD, 2018-01 .. 2026-11
(START_YEAR=2012 for earlier years, if Dukascopy has them: the years before Exness's archive are out of sample).

Hourly candles come one file per month, daily candles one file per year, so the whole history is
~220 requests instead of ~4,700 minute files. One request every PAUSE seconds; stops at the first 429.
    python3 duka_hourly.py [output folder]      (default: ../data/duka, kept out of git)
Output: LIGHTCMDUSD_H1.parquet and LIGHTCMDUSD_D1.parquet (ts in UTC). Raw files are cached, so a stopped run resumes.
Then: python3 intraday_hourly.py <output folder>
"""
import datetime as dt
import lzma
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

INST, PAUSE, SCALE = "LIGHTCMDUSD", float(os.environ.get("PAUSE", "4")), 1000.0
BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "duka")
RAW = os.path.join(BASE, "raw")
os.makedirs(RAW, exist_ok=True)
log = lambda *a: print(dt.datetime.now().strftime("%m-%d %H:%M:%S"), *a, flush=True)


def parse(raw, start):
    a = np.frombuffer(raw, dtype=">u4").reshape(-1, 6)
    v = np.frombuffer(raw, dtype=">f4").reshape(-1, 6)[:, 5].astype(np.float32)
    ts = np.datetime64(start) + a[:, 0].astype(np.int64).astype("timedelta64[s]")
    return pd.DataFrame({"ts": ts, "o": a[:, 1] / SCALE, "c": a[:, 2] / SCALE, "l": a[:, 3] / SCALE,
                         "h": a[:, 4] / SCALE, "v": v})


def fetch(S, url, cache):
    if os.path.exists(cache):
        return open(cache, "rb").read()
    r = S.get(url, timeout=60)
    time.sleep(PAUSE)
    if r.status_code == 429:
        log("429 rate limit, stopping politely")
        sys.exit(3)
    if r.status_code == 404 or not r.content:
        open(cache, "wb").close()
        return b""
    r.raise_for_status()
    open(cache, "wb").write(r.content)
    return r.content


if __name__ == "__main__":
    S = requests.Session()
    jobs = []
    for y in range(int(os.environ.get("START_YEAR", "2018")), 2027):
        for side in ("BID", "ASK"):
            jobs.append((f"{INST}/{y}/{side}_candles_day_1.bi5", f"D_{y}_{side}", f"{y}-01-01", "D", side))
            for mo in range(1, 13):
                if dt.date(y, mo, 1) >= dt.date(2026, 12, 1):
                    continue
                jobs.append((f"{INST}/{y}/{mo - 1:02d}/{side}_candles_hour_1.bi5", f"H_{y}_{mo:02d}_{side}",
                             f"{y}-{mo:02d}-01", "H", side))
    frames = {("D", "BID"): [], ("D", "ASK"): [], ("H", "BID"): [], ("H", "ASK"): []}
    for i, (path, name, start, tf, side) in enumerate(jobs):
        raw = fetch(S, "https://datafeed.dukascopy.com/datafeed/" + path, os.path.join(RAW, name + ".bi5"))
        if raw:
            frames[(tf, side)].append(parse(lzma.decompress(raw), start))
        if i % 25 == 0:
            log(i, "of", len(jobs), name)
    for tf in ("D", "H"):
        b = pd.concat(frames[(tf, "BID")]).add_prefix("b").rename(columns={"bts": "ts"})
        a = pd.concat(frames[(tf, "ASK")]).add_prefix("a").rename(columns={"ats": "ts"})
        j = b.merge(a, on="ts").sort_values("ts")
        j = j[(j.bv > 0) | (j.av > 0)]
        j.to_parquet(os.path.join(BASE, f"{INST}_{tf}1.parquet"), index=False)
        log(tf, len(j), "rows", j.ts.min(), j.ts.max())
    log("DONE")
