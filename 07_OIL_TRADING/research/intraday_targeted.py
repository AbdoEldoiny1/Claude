"""Minute-level tests on the days fetched by duka_targeted.py (Dukascopy 1-minute BID/ASK candles of the WTI CFD,
LIGHTCMDUSD, 2018-2026). All times are New York.

E) EIA crude oil inventory report, Wednesday 10:30 (BID and ASK are fetched for every Wednesday):
   - what trading at the release really costs: the bid/ask spread minute by minute;
   - the first move (10:30 -> 10:32 or 10:35) and what follows: follow it or fade it until 10:45 / 11:00 / 12:00 /
     14:25, in at the real ask/bid and out at the real bid/ask. Side chosen on 2018-2022, judged on 2023-2026;
   - drift before the release: does 10:00 -> 10:29 point the way of the release move? Traded through the release;
   - control: Wednesdays of weeks where a Monday-Wednesday federal holiday moved the report (no 10:30 release).
H) pre-holiday days P and the session before (P-1), BID only: the path from the trade's entry (P-1 14:25) to its
   exit (P 14:25) and just after; controls: the same two sessions one week earlier (P-6 -> P-5).
S) the settlement window (14:28-14:30) on every fetched day: 14:25 -> 14:30 and 14:30 -> 14:35, and whether it
   follows the day's move. A description, no costs.
    python3 intraday_targeted.py <folder with YYYY-MM-DD_BID.parquet / _ASK.parquet> [output.json]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(HERE)
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "duka", "days")
OUTJ = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "intraday_targeted.json")
CUT = pd.Timestamp("2023-01-01")
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-16"))
HOL = nymex_holidays("2017-01-01", "2027-12-31").index


def load(side):
    files = sorted(glob.glob(os.path.join(SRC, f"*_{side}.parquet")))
    if not files:
        return None
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    x = side[0].lower()
    d = d[d[x + "v"] > 0]                                   # minutes without ticks are flat fillers
    d["t"] = pd.to_datetime(d.ts).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    return d.drop_duplicates("t").set_index("t").sort_index()[[x + "c"]].astype(float)


def px(times, closes, ts, stale=5):
    """Price at each time: close of the last minute bar that ended by then, if it ended within `stale` minutes."""
    ts = np.asarray(ts, dtype="datetime64[ns]")
    j = np.searchsorted(times, ts - np.timedelta64(1, "m"), side="right") - 1
    jj = np.clip(j, 0, len(times) - 1)
    ok = (j >= 0) & (times[jj] >= ts - np.timedelta64(stale, "m"))
    return np.where(ok, closes[jj], np.nan)


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2) if len(x) > 2 else None


def mean_pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return round(float(x.mean() * 100), 3) if len(x) else None


def ok_day(d):
    return d not in HOL and not (SKIP[0] <= d <= SKIP[1])


bid, ask = load("BID"), load("ASK")
if bid is None:
    sys.exit(f"no *_BID.parquet files in {SRC}")
BT, BC = bid.index.values, bid.bc.values
res = {"source": SRC, "minutes_bid": int(len(bid)), "minutes_ask": int(0 if ask is None else len(ask)),
       "first": str(bid.index[0]), "last": str(bid.index[-1]), "IS_OOS_split": str(CUT.date())}
off = lambda hhmm: pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))

# E) EIA Wednesday 10:30 ------------------------------------------------------------------------------------------------
if ask is not None:
    ba = bid.join(ask, how="inner")
    T, B, A = ba.index.values, ba.bc.values, ba.ac.values
    fed = USFederalHolidayCalendar().holidays("2017-01-01", "2027-12-31")
    monday = lambda d: (d - pd.Timedelta(days=d.dayofweek)).normalize()
    moved = {monday(d) for d in fed if d.dayofweek <= 2}
    weds = pd.DatetimeIndex(sorted({d for d in ba.index.normalize() if d.dayofweek == 2 and ok_day(d)}))
    GRID = ["10:00", "10:20", "10:25", "10:29", "10:30", "10:31", "10:32", "10:33", "10:35", "10:40", "10:45", "11:00",
            "11:30", "12:00", "14:25"]

    def table(days):
        ts = np.array([[np.datetime64(d + off(g)) for g in GRID] for d in days], dtype="datetime64[ns]")
        b, a = px(T, B, ts.ravel()).reshape(ts.shape), px(T, A, ts.ravel()).reshape(ts.shape)
        return pd.DataFrame(b, index=days, columns=GRID), pd.DataFrame(a, index=days, columns=GRID)

    def trades(b, a, t_in, t_out, ref="10:30"):
        mid = (b + a) / 2
        move = np.log(mid[t_in] / mid[ref])
        side = np.sign(move)
        long_ret = np.log(b[t_out] / a[t_in])                   # buy at the ask, sell at the bid
        short_ret = np.log(b[t_in] / a[t_out])                  # sell at the bid, buy back at the ask
        follow = np.where(side > 0, long_ret, np.where(side < 0, short_ret, np.nan))
        fade = np.where(side > 0, short_ret, np.where(side < 0, long_ret, np.nan))
        gross = side * np.log(mid[t_out] / mid[t_in])
        return pd.DataFrame({"move": move, "follow": follow, "fade": fade, "gross_follow": gross}, index=b.index)

    out = {}
    for name, days in (("report_wednesdays", weds[~weds.map(monday).isin(moved)]),
                       ("control_no_report", weds[weds.map(monday).isin(moved)])):
        if len(days) < 5:
            out[name] = dict(n=int(len(days)))
            continue
        b, a = table(days)
        mid = (b + a) / 2
        spr = (a - b) / mid * 100
        row = dict(n=int(len(days)),
                   spread_median_pct={g: round(float(spr[g].median()), 4) for g in GRID},
                   spread_p90_pct={g: round(float(spr[g].quantile(0.9)), 4) for g in GRID},
                   median_abs_move_10_30_to_10_35_pct=round(float(np.log(mid["10:35"] / mid["10:30"]).abs().median() * 100), 3))
        pre = np.log(mid["10:29"] / mid["10:00"])
        rel = np.log(mid["10:35"] / mid["10:30"])
        row["pre_release_drift"] = dict(corr_with_release_move=round(float(pre.corr(rel)), 3))
        through = trades(b, a, "10:29", "10:35", ref="10:00")    # trade the pre-release drift through the release
        isd, osd = through.index < CUT, through.index >= CUT
        row["pre_release_drift"].update(follow_IS_pct=mean_pct(through.follow[isd]), follow_IS_t=tstat(through.follow[isd]),
                                        follow_OOS_pct=mean_pct(through.follow[osd]), follow_OOS_t=tstat(through.follow[osd]),
                                        gross_OOS_pct=mean_pct(through.gross_follow[osd]))
        legs = {}
        for t_in in ("10:32", "10:35"):
            for t_out in ("10:45", "11:00", "12:00", "14:25"):
                x = trades(b, a, t_in, t_out)
                isd, osd = x.index < CUT, x.index >= CUT
                side = "follow" if np.nanmean(x.follow[isd]) >= np.nanmean(x.fade[isd]) else "fade"
                big = x.move.abs() >= x.move[isd].abs().median()
                legs[f"{t_in}_to_{t_out}"] = dict(
                    follow_IS_pct=mean_pct(x.follow[isd]), follow_IS_t=tstat(x.follow[isd]),
                    fade_IS_pct=mean_pct(x.fade[isd]), fade_IS_t=tstat(x.fade[isd]),
                    gross_follow_IS_pct=mean_pct(x.gross_follow[isd]), gross_follow_OOS_pct=mean_pct(x.gross_follow[osd]),
                    chosen_on_IS=side, OOS_pct=mean_pct(x[side][osd]), OOS_t=tstat(x[side][osd]),
                    OOS_big_first_moves_pct=mean_pct(x[side][osd & big]), n_OOS=int(np.isfinite(x[side][osd]).sum()))
        row["after_the_first_move"] = legs
        out[name] = row
    res["E_EIA_wednesday"] = out

# H) pre-holiday path, BID only ------------------------------------------------------------------------------------------
td = pd.bdate_range("2017-12-01", "2026-12-31")
td = td[~td.isin(HOL)]
pre_days = [p for p in pre_holiday_days(td).index if p >= pd.Timestamp("2018-01-01") and ok_day(p)]
POINTS = [("entry P-1 14:25", -1, "14:25"), ("P-1 14:31", -1, "14:31"), ("P-1 16:59", -1, "16:59"),
          ("reopen 18:05", 0, "18:05"), ("P 03:00", 0, "03:00"), ("P 09:00", 0, "09:00"), ("P 10:00", 0, "10:00"),
          ("P 12:00", 0, "12:00"), ("P 13:00", 0, "13:00"), ("P 14:00", 0, "14:00"), ("exit P 14:25", 0, "14:25"),
          ("P 14:31", 0, "14:31"), ("P 16:59", 0, "16:59")]


def stamp(p, prev, k, hhmm):
    if hhmm == "18:05":                                      # the session of P opens the evening before P
        return np.datetime64(p - pd.Timedelta(days=1) + off(hhmm))
    return np.datetime64((prev if k == -1 else p) + off(hhmm))


def path(pairs):
    rows = {}
    for p, prev in pairs:
        ts = np.array([stamp(p, prev, k, h) for _, k, h in POINTS], dtype="datetime64[ns]")
        v = px(BT, BC, ts)
        if np.isfinite(v[0]):
            rows[p] = np.log(v / v[0])
        # stale or missing points stay NaN (early closes, Monday sessions opening on Sunday)
    return pd.DataFrame.from_dict(rows, orient="index", columns=[n for n, _, _ in POINTS])


ev_pairs = [(p, td[td.get_loc(p) - 1]) for p in pre_days]
ct_pairs = [(td[td.get_loc(p) - 5], td[td.get_loc(p) - 6]) for p in pre_days]
pe, pc = path(ev_pairs), path(ct_pairs)
PIECES = [("settlement P-1 (14:25->14:31)", "entry P-1 14:25", "P-1 14:31"),
          ("after the P-1 settlement (->16:59)", "P-1 14:31", "P-1 16:59"),
          ("close -> reopen", "P-1 16:59", "reopen 18:05"),
          ("night (reopen -> 09:00)", "reopen 18:05", "P 09:00"),
          ("morning (09:00 -> 12:00)", "P 09:00", "P 12:00"),
          ("afternoon (12:00 -> 14:25)", "P 12:00", "exit P 14:25"),
          ("whole trade (P-1 14:25 -> P 14:25)", "entry P-1 14:25", "exit P 14:25"),
          ("settlement P (14:25->14:31)", "exit P 14:25", "P 14:31"),
          ("after the P settlement (->16:59)", "P 14:31", "P 16:59")]
hres = {"events": int(len(pe)), "controls": int(len(pc)),
        "mean_path_pct": {c: [mean_pct(pe[c]), mean_pct(pc[c])] for c in pe.columns},
        "path_note": "[pre-holiday, same sessions one week earlier], % from the entry price"}
for name, a, b in PIECES:
    e, c = pe[b] - pe[a], pc[b] - pc[a]
    hres[name] = dict(pre_holiday_pct=mean_pct(e), t=tstat(e), n=int(e.notna().sum()), control_pct=mean_pct(c),
                      IS_pct=mean_pct(e[e.index < CUT]), OOS_pct=mean_pct(e[e.index >= CUT]))
res["H_pre_holiday_path"] = hres

# S) settlement window on every fetched day ------------------------------------------------------------------------------
days = pd.DatetimeIndex(sorted({d for d in bid.index.normalize() if d.dayofweek < 5 and ok_day(d)}))
ts = np.array([[np.datetime64(d + off(g)) for g in ("09:00", "14:25", "14:30", "14:35")] for d in days], dtype="datetime64[ns]")
v = pd.DataFrame(px(BT, BC, ts.ravel()).reshape(ts.shape), index=days, columns=["09:00", "14:25", "14:30", "14:35"])
day_move = np.log(v["14:25"] / v["09:00"])
into, after = np.log(v["14:30"] / v["14:25"]), np.log(v["14:35"] / v["14:30"])
sres = {"days": int(into.notna().sum())}
for part, m in (("all", np.ones(len(v), bool)), ("IS", v.index < CUT), ("OOS", v.index >= CUT)):
    sres[part] = dict(into_settlement_pct=mean_pct(into[m]), into_t=tstat(into[m]), after_settlement_pct=mean_pct(after[m]),
                      after_t=tstat(after[m]), corr_day_move_vs_into=round(float(day_move[m].corr(into[m])), 3),
                      corr_into_vs_after=round(float(into[m].corr(after[m])), 3),
                      follow_day_into_settle_pct=mean_pct((np.sign(day_move) * into)[m]))
res["S_settlement_window"] = sres

os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
if "E_EIA_wednesday" in res:
    for name, row in res["E_EIA_wednesday"].items():
        print("== E", name, "n", row.get("n"), "| median |move| 10:30-10:35 %", row.get("median_abs_move_10_30_to_10_35_pct"))
        if "spread_median_pct" in row:
            print("   spread median %:", {k: row["spread_median_pct"][k] for k in ("10:25", "10:30", "10:31", "10:32", "10:35", "11:00")})
            print("   pre-release drift:", row["pre_release_drift"])
            for leg, s in row["after_the_first_move"].items():
                print(f"   {leg}: IS follow {s['follow_IS_pct']} (t {s['follow_IS_t']}) fade {s['fade_IS_pct']} -> {s['chosen_on_IS']}"
                      f" | OOS {s['OOS_pct']} (t {s['OOS_t']}, n {s['n_OOS']}) big {s['OOS_big_first_moves_pct']}"
                      f" | gross follow IS {s['gross_follow_IS_pct']} OOS {s['gross_follow_OOS_pct']}")
print("== H pre-holiday path: events", hres["events"], "controls", hres["controls"])
for name, _, _ in PIECES:
    print(f"   {name:40s}", hres[name])
print("== S settlement window:", json.dumps(sres))
