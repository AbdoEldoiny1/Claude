"""Exness USOIL (a WTI CFD; or another symbol) bid/ask ticks -> 1-minute and 1-hour bid/ask candles, in the Dukascopy file formats.

Exness publishes its tick history for free, one zip per symbol and month (ticks.ex2archive.com; CSV columns Exness,
Symbol, Timestamp in UTC, Bid, Ask). USOIL starts in 2019. These are a retail broker's own quotes, so the spreads are
the ones a CFD trader actually pays.
One download every PAUSE seconds (default 3); a month already converted is skipped (rerun resumes); each zip is
deleted once converted; stops at the first refusal (403/429).
Writes, for intraday_targeted.py:  <out>/days/YYYY-MM_BID.parquet and YYYY-MM_ASK.parquet
    minute bars: ts (UTC, minute start), bo/bh/bl/bc = open/high/low/close bid, bv = number of ticks (ao/... for the ask)
and for intraday_hourly.py:       <out>/LIGHTCMDUSD_H1.parquet (hour bars from those minutes, same columns), <out>/SOURCE
    python3 -I exness_ticks.py [out_folder] [first YYYY-MM] [last YYYY-MM]    (default ../data/exness 2019-01 2026-11)
    SYMBOL=UKOIL python3 -I exness_ticks.py ../data/exness/ukoil     (Brent; XNGUSD = natural gas; default USOIL)
"""
import glob
import io
import os
import sys
import time
import zipfile

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "data", "exness")
FIRST = sys.argv[2] if len(sys.argv) > 2 else "2019-01"
LAST = sys.argv[3] if len(sys.argv) > 3 else "2026-11"
PAUSE = float(os.environ.get("PAUSE", "3"))
SYMBOL = os.environ.get("SYMBOL", "USOIL")                         # also UKOIL (Brent), XNGUSD (natural gas)
URL = "https://ticks.ex2archive.com/ticks/{s}/{y}/{m:02d}/Exness_{s}_{y}_{m:02d}.zip"
DAYS = os.path.join(OUT, "days")
os.makedirs(DAYS, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def minute_bars(zbytes):
    """Ticks -> minute bars per side; read in chunks, which arrive in time order."""
    z = zipfile.ZipFile(io.BytesIO(zbytes))
    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    parts = []
    with z.open(name) as f:
        for ch in pd.read_csv(f, usecols=["Timestamp", "Bid", "Ask"], chunksize=1_000_000):
            ch = ch.dropna()
            ch = ch[(ch.Bid > 0) & (ch.Ask > 0)]
            ch["ts"] = pd.to_datetime(ch.Timestamp, format="ISO8601", utc=True).dt.tz_localize(None).dt.floor("min")
            g = ch.groupby("ts", sort=True)
            parts.append(pd.DataFrame({"bo": g.Bid.first(), "bh": g.Bid.max(), "bl": g.Bid.min(), "bc": g.Bid.last(), "bv": g.Bid.size(),
                                       "ao": g.Ask.first(), "ah": g.Ask.max(), "al": g.Ask.min(), "ac": g.Ask.last()}))
    m = pd.concat(parts)
    g = m.groupby(level=0, sort=True)                                # a minute cut by a chunk edge is merged here
    m = pd.DataFrame({"bo": g.bo.first(), "bh": g.bh.max(), "bl": g.bl.min(), "bc": g.bc.last(), "bv": g.bv.sum(),
                      "ao": g.ao.first(), "ah": g.ah.max(), "al": g.al.min(), "ac": g.ac.last()})
    m["av"] = m.bv
    return m.rename_axis("ts").reset_index()


def hour_bars(m):
    g = m.groupby(m.ts.dt.floor("h"), sort=True)
    return pd.DataFrame({"bo": g.bo.first(), "bc": g.bc.last(), "bl": g.bl.min(), "bh": g.bh.max(), "bv": g.bv.sum(),
                         "ao": g.ao.first(), "ac": g.ac.last(), "al": g.al.min(), "ah": g.ah.max(), "av": g.av.sum()}).rename_axis("ts").reset_index()


S = requests.Session()
S.headers["User-Agent"] = "oil-research-script"
for per in pd.period_range(FIRST, LAST, freq="M"):
    tag = f"{per.year}-{per.month:02d}"
    fb, fa = os.path.join(DAYS, f"{tag}_BID.parquet"), os.path.join(DAYS, f"{tag}_ASK.parquet")
    if os.path.exists(fb) and os.path.exists(fa):
        continue
    url = URL.format(s=SYMBOL, y=per.year, m=per.month)
    try:
        r = S.get(url, timeout=180)
    except requests.RequestException as e:
        log(tag, "network error, stopping:", type(e).__name__)
        break
    time.sleep(PAUSE)
    if r.status_code == 404:
        log(tag, "not in the archive")
        continue
    if r.status_code != 200:
        log(tag, "HTTP", r.status_code, "- stopping politely")
        break
    m = minute_bars(r.content)
    m[["ts", "bo", "bh", "bl", "bc", "bv"]].to_parquet(fb, index=False)
    m[["ts", "ao", "ah", "al", "ac", "av"]].to_parquet(fa, index=False)
    log(tag, f"{len(r.content) / 1e6:.1f} MB -> {len(m)} minutes, median spread {float((m.ac - m.bc).median()):.3f}")

files = sorted(glob.glob(os.path.join(DAYS, "*_BID.parquet")))
if files:
    m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True)
    hour_bars(m.sort_values("ts")).to_parquet(os.path.join(OUT, "LIGHTCMDUSD_H1.parquet"), index=False)
    open(os.path.join(OUT, "SOURCE"), "w").write(f"Exness {SYMBOL} hourly bid/ask (from its public tick history)\n")
    log("hour file:", len(m), "minutes,", m.ts.min(), "->", m.ts.max())
