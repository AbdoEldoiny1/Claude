"""Daily data for the gold study (everything but the Exness ticks, which exness_ticks.py fetches).

Sources (all public, no key; one request at a time with a pause):
  Yahoo (yfinance), daily OHLC, unadjusted and adjusted close:
      GLD   SPDR Gold Shares, an ETF holding bullion (from 2004-11): the main daily gold series, no futures roll
      GC=F  COMEX gold front future (from 2000-08): rolls to the next active month with a small jump (contango)
      SI=F silver, PL=F platinum, HG=F copper, CL=F WTI, GDX gold miners, DX-Y.NYB dollar index, ^TNX 10-year yield,
      ^IRX 13-week bill, ^GSPC S&P 500, ^VIX
  FRED (fredgraph.csv): DFII10 10-year TIPS real yield, DGS10, DGS2, DGS3MO, T10YIE 10-year breakeven, DFF fed funds,
      DTWEXBGS broad dollar, DEXUSEU, DEXJPUS, DEXCHUS, BAMLH0A0HYM2 high-yield spread
  CFTC public reporting API (publicreporting.cftc.gov), COMEX gold, market code 088691:
      legacy futures-only (dataset 6dca-aqww, from 1986) -> data/cot_legacy_gold.csv
      disaggregated futures-only (dataset 72hh-3qpy, from 2006) -> data/cot_disagg_gold.csv
  FOMC announcement days: copied from 07_OIL_TRADING/data/fomc_dates.csv (federalreserve.gov, scheduled meetings)
Not used: LBMA prices (prices.lbma.org.uk is behind a bot check), Stooq (same), FRED's old LBMA series (removed).
    python3 -I fetch_data.py                 (writes into ../data; a file is rewritten each run)
    PARTS=fred,cftc python3 -I fetch_data.py (only some parts: yahoo, fred, cftc, fomc)
"""
import os
import shutil
import sys
import time

import pandas as pd
import requests
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
PAUSE = 4
YAHOO = {"GLD": "GLD", "GC=F": "GCF", "SI=F": "SIF", "PL=F": "PLF", "HG=F": "HGF", "CL=F": "CLF", "GDX": "GDX",
         "DX-Y.NYB": "DXY", "^TNX": "TNX", "^IRX": "IRX", "^GSPC": "SPX", "^VIX": "VIX"}
FRED = ["DFII10", "DGS10", "DGS2", "DGS3MO", "T10YIE", "DFF", "DTWEXBGS", "DEXUSEU", "DEXJPUS", "DEXCHUS", "BAMLH0A0HYM2"]
CFTC = {"cot_legacy_gold.csv": "6dca-aqww", "cot_disagg_gold.csv": "72hh-3qpy"}
GOLD_CODE = "088691"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


PARTS = set(os.environ.get("PARTS", "yahoo,fred,cftc,fomc").split(","))


def get(S, url, **kw):
    """GET with 3 tries (the proxy sometimes drops a connection); None if all fail."""
    for wait in (0, 10, 30):
        time.sleep(wait)
        try:
            return S.get(url, timeout=120, **kw)
        except requests.RequestException as e:
            log(url[:60], "error", type(e).__name__)
    return None


def yahoo(ticker):
    for wait in (0, 10, 30):
        time.sleep(wait)
        try:
            d = yf.download(ticker, period="max", interval="1d", auto_adjust=False, progress=False, threads=False)
        except Exception as e:                                       # noqa: BLE001
            log(ticker, "error", type(e).__name__)
            d = None
        if d is not None and len(d):
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            return d
    return None


ok = True
for t, name in (YAHOO.items() if "yahoo" in PARTS else []):
    d = yahoo(t)
    if d is None:
        log(t, "no data (Yahoo refused or empty)")
        ok = False
    else:
        d.index.name = "Date"
        d.to_csv(os.path.join(DATA, f"{name}_1d.csv"))
        log(t, len(d), "days", d.index[0].date(), "->", d.index[-1].date())
    time.sleep(PAUSE)

S = requests.Session()
# the library's own User-Agent: FRED stalls requests that send an unknown one
fred = []
for sid in (FRED if "fred" in PARTS else []):
    r = get(S, f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
    time.sleep(2)
    if r is None or r.status_code != 200:
        log("FRED", sid, "HTTP", None if r is None else r.status_code)
        ok = False
        continue
    s = pd.read_csv(pd.io.common.StringIO(r.text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].rename(sid)
    fred.append(s)
    log("FRED", sid, s.dropna().index[0].date(), "->", s.dropna().index[-1].date())
if fred:
    pd.concat(fred, axis=1).rename_axis("Date").to_csv(os.path.join(DATA, "fred_daily.csv"))

for fname, ds in (CFTC.items() if "cftc" in PARTS else []):
    rows, off = [], 0
    while True:
        r = get(S, f"https://publicreporting.cftc.gov/resource/{ds}.json",
                params={"$where": f"cftc_contract_market_code='{GOLD_CODE}'", "$limit": 5000, "$offset": off,
                        "$order": "report_date_as_yyyy_mm_dd"})
        time.sleep(2)
        if r is None or r.status_code != 200:
            log("CFTC", ds, "HTTP", None if r is None else r.status_code)
            ok = False
            break
        part = r.json()
        rows += part
        if len(part) < 5000:
            break
        off += 5000
    if not rows:
        continue
    c = pd.DataFrame(rows)
    c["report_date"] = pd.to_datetime(c.report_date_as_yyyy_mm_dd).dt.normalize()
    if ds == "6dca-aqww":
        keep = {"open_interest_all": "oi", "noncomm_positions_long_all": "nc_long", "noncomm_positions_short_all": "nc_short",
                "noncomm_postions_spread_all": "nc_spread", "comm_positions_long_all": "c_long",
                "comm_positions_short_all": "c_short", "nonrept_positions_long_all": "small_long",
                "nonrept_positions_short_all": "small_short"}
    else:
        keep = {"open_interest_all": "oi", "prod_merc_positions_long": "producer_long",
                "prod_merc_positions_short": "producer_short", "swap_positions_long_all": "swap_long",
                "swap__positions_short_all": "swap_short", "m_money_positions_long_all": "mm_long",
                "m_money_positions_short_all": "mm_short", "m_money_positions_spread": "mm_spread",
                "other_rept_positions_long": "other_long", "other_rept_positions_short": "other_short",
                "nonrept_positions_long_all": "small_long", "nonrept_positions_short_all": "small_short"}
    missing = [k for k in keep if k not in c.columns]
    if missing:
        log("CFTC", ds, "columns not found:", missing)
    out = c[["report_date"] + [k for k in keep if k in c.columns]].rename(columns=keep)
    for k in out.columns[1:]:
        out[k] = pd.to_numeric(out[k], errors="coerce")
    out = out.drop_duplicates("report_date").sort_values("report_date")
    out.to_csv(os.path.join(DATA, fname), index=False)
    log("CFTC", fname, len(out), "reports", out.report_date.iloc[0].date(), "->", out.report_date.iloc[-1].date())

src = os.path.join(ROOT, "..", "07_OIL_TRADING", "data", "fomc_dates.csv")
if "fomc" in PARTS and os.path.exists(src):
    shutil.copy(src, os.path.join(DATA, "fomc_dates.csv"))
    log("FOMC dates copied")
sys.exit(0 if ok else 1)
