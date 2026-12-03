"""Exness gold bid/ask ticks (XAUUSDc, the Standard Cent account's own quotes) -> 1-minute and 1-hour bid/ask candles.

Exness publishes its tick history for free, one zip per symbol and month (ticks.ex2archive.com; CSV columns Exness,
Symbol, Timestamp in UTC, Bid, Ask). Gold has three feeds there:
  XAUUSDc  Standard Cent account (the user's account type)
  XAUUSDm  Standard account: the same quotes as the cent one (2020-01: 1,360,290 vs 1,360,292 ticks, spread 0.26 both)
  XAUUSD   a tighter feed (2020-01: spread 0.163, same mid prices)
XAUUSD and XAUUSDm start in 2015-08, XAUUSDc a few months later, so a month XAUUSDc does not have is taken from
XAUUSDm (FALLBACK). These are a retail broker's own quotes, so the spreads are the ones a CFD trader actually pays.
One download every PAUSE seconds (default 3); a month already converted is skipped (rerun resumes); nothing is kept
on disk but the minute bars; stops at the first refusal (403/429) or network error.
Writes  <out>/days/YYYY-MM_BID.parquet and YYYY-MM_ASK.parquet
            minute bars: ts (UTC, minute start), bo/bh/bl/bc = open/high/low/close bid, bv = number of ticks (ao/... ask)
        <out>/days/YYYY-MM_SOURCE.txt (which feed the month came from)
        <out>/XAUUSD_H1.parquet (hour bars from those minutes, same columns) and <out>/SOURCE
    python3 -I exness_ticks.py [out_folder] [first YYYY-MM] [last YYYY-MM]    (default ../data/exness 2015-08 2026-11)
    SYMBOL=XAUUSD FALLBACK= python3 -I exness_ticks.py ../data/exness/raw_feed      (the tighter feed alone)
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
FIRST = sys.argv[2] if len(sys.argv) > 2 else "2015-08"
LAST = sys.argv[3] if len(sys.argv) > 3 else "2026-11"
PAUSE = float(os.environ.get("PAUSE", "3"))
SYMBOL = os.environ.get("SYMBOL", "XAUUSDc")           # the cent account's gold
FALLBACK = os.environ.get("FALLBACK", "XAUUSDm")       # same quotes; used for a month SYMBOL does not have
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
        for ch in pd.read_csv(f, usecols=["Timestamp", "Bid", "Ask"], chunksize=2_000_000):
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


def fetch(per):
    """(symbol, response) for the first feed that has the month; (None, None) if none has it; raises StopIteration to stop."""
    for sym in [SYMBOL] + ([FALLBACK] if FALLBACK and FALLBACK != SYMBOL else []):
        try:
            r = S.get(URL.format(s=sym, y=per.year, m=per.month), timeout=600)
        except requests.RequestException as e:
            log(per, sym, "network error, stopping:", type(e).__name__)
            raise StopIteration
        time.sleep(PAUSE)
        if r.status_code == 404:
            log(per, sym, "not in the archive")
            continue
        if r.status_code != 200:
            log(per, sym, "HTTP", r.status_code, "- stopping politely")
            raise StopIteration
        return sym, r
    return None, None


S = requests.Session()
S.headers["User-Agent"] = "gold-research-script"
for per in pd.period_range(FIRST, LAST, freq="M"):
    tag = f"{per.year}-{per.month:02d}"
    fb, fa = os.path.join(DAYS, f"{tag}_BID.parquet"), os.path.join(DAYS, f"{tag}_ASK.parquet")
    if os.path.exists(fb) and os.path.exists(fa):
        continue
    try:
        sym, r = fetch(per)
    except StopIteration:
        break
    if sym is None:
        continue
    m = minute_bars(r.content)
    m[["ts", "bo", "bh", "bl", "bc", "bv"]].to_parquet(fb, index=False)
    m[["ts", "ao", "ah", "al", "ac", "av"]].to_parquet(fa, index=False)
    open(os.path.join(DAYS, f"{tag}_SOURCE.txt"), "w").write(sym + "\n")
    log(tag, sym, f"{len(r.content) / 1e6:.1f} MB -> {len(m)} minutes, median spread {float((m.ac - m.bc).median()):.3f}")
    del r, m

files = sorted(glob.glob(os.path.join(DAYS, "*_BID.parquet")))
if files:
    m = pd.concat([pd.read_parquet(f).merge(pd.read_parquet(f.replace("_BID", "_ASK")), on="ts") for f in files], ignore_index=True)
    hour_bars(m.sort_values("ts")).to_parquet(os.path.join(OUT, "XAUUSD_H1.parquet"), index=False)
    open(os.path.join(OUT, "SOURCE"), "w").write(f"Exness {SYMBOL} hourly bid/ask (public tick history; {FALLBACK} where {SYMBOL} has no month)\n")
    log("hour file:", len(m), "minutes,", m.ts.min(), "->", m.ts.max())
