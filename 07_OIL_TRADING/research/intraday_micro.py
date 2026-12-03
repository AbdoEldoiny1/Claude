"""Phase B of the deep search: the smallest intraday 'loopholes', with REAL bid/ask prices.

Data: Dukascopy 1-minute BID and ASK candles of the WTI CFD (LIGHTCMDUSD), 2018-2026, UTC.
A long trade buys at the ASK and sells at the BID; a short sells at the BID and buys at the ASK,
so every result below already pays the real spread of that minute. Extra slippage: 0.01 $/bbl per side.

Split: choose on 2018-2022 (IS), judge on 2023-2026 (OOS). Times are New York time (handles DST).

Sections
  B1 spread by hour of day                       (what a trade really costs, by time)
  B2 hour-of-day drift: buy/sell one hour         (is any hour reliably up or down, after spread?)
  B3 EIA Wednesday 10:30: follow or fade the first-minute move, exit 11:00 / 12:00
  B4 API Tuesday 16:30: same idea
  B5 daily settlement 14:28-14:30: drift after settlement until 17:00
  B6 Sunday reopen (18:00): fade or follow the weekend gap during the first hours
  B7 big 5-minute moves: fade or follow for 15/30/60 minutes
  B8 New York open range (9:00-9:30) breakout, exit 14:30
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/duka")
SLIP = 0.01
CUT = pd.Timestamp("2023-01-01", tz="America/New_York")

files = sorted(glob.glob(os.path.join(SRC, "LIGHTCMDUSD_*.parquet")))
m = pd.concat([pd.read_parquet(f) for f in files])
m["ts"] = pd.to_datetime(m["ts"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
m = m.drop_duplicates("ts").set_index("ts").sort_index()
m["mid"] = (m.bc + m.ac) / 2
m["spr"] = m.ac - m.bc
# remove the CFD's contract-roll jumps: a gap of > 2.5% between consecutive minutes at a session open
gap = (m.mid / m.mid.shift(1) - 1).abs()
m["jump"] = (gap > 0.025) & ((m.index.to_series().diff() > pd.Timedelta(minutes=30)).values)
m["date"] = m.index.date
m["hhmm"] = m.index.hour * 100 + m.index.minute
m["dow"] = m.index.dayofweek
print("minutes", len(m), m.index[0], m.index[-1], "median spread", round(float(m.spr.median()), 4))
res = {"data": dict(first=str(m.index[0]), last=str(m.index[-1]), minutes=int(len(m)),
                    median_spread=round(float(m.spr.median()), 4))}


def at(day_df, hhmm):
    """Row at the first minute >= hhmm within a day's frame (or None)."""
    x = day_df[day_df.hhmm >= hhmm]
    return None if x.empty else x.iloc[0]


def trade_pnl(entry, exit_, direction):
    """$/bbl for a trade entered at row `entry` and exited at row `exit_`, paying bid/ask + slippage."""
    if direction > 0:
        return (exit_.bc - entry.ac) - 2 * SLIP
    return (entry.bc - exit_.ac) - 2 * SLIP


def summarize(pnls, dates):
    s = pd.Series(pnls, index=pd.DatetimeIndex(dates).tz_localize("America/New_York") if dates and getattr(pd.DatetimeIndex(dates), "tz", None) is None else pd.DatetimeIndex(dates))
    out = {}
    for tag, part in (("IS", s[s.index < CUT]), ("OOS", s[s.index >= CUT])):
        if len(part) < 10:
            out[tag] = dict(n=int(len(part)))
            continue
        out[tag] = dict(n=int(len(part)), mean=round(float(part.mean()), 4), win=round(float((part > 0).mean()), 3),
                        t=round(float(part.mean() / part.std(ddof=1) * np.sqrt(len(part))), 2), total=round(float(part.sum()), 2))
    return out


days = {d: g for d, g in m.groupby("date")}

# ---------------- B1 spread by hour
sp = m.groupby(m.index.hour).spr.median().round(4)
res["B1_median_spread_by_NY_hour"] = sp.to_dict()

# ---------------- B2 hour-of-day: buy at hh:00, sell at hh:59 (and the opposite)
hour_rows = []
for h in range(24):
    sub = m[(m.index.minute == 0) & (m.index.hour == h)]
    end = m[(m.index.minute == 59) & (m.index.hour == h)]
    j = sub[["ac", "bc", "mid", "date"]].join(end[["ac", "bc", "mid", "date"]].set_index("date"), on="date", rsuffix="_e").dropna()
    if len(j) < 100:
        continue
    gross = j.mid_e - j.mid
    long_net = (j.bc_e - j.ac) - 2 * SLIP
    short_net = (j.bc - j.ac_e) - 2 * SLIP
    isd = j.index < CUT
    hour_rows.append(dict(hour=h, n=len(j), gross_IS=round(float(gross[isd].mean()), 4), gross_OOS=round(float(gross[~isd].mean()), 4),
                          long_net_IS=round(float(long_net[isd].mean()), 4), long_net_OOS=round(float(long_net[~isd].mean()), 4),
                          short_net_IS=round(float(short_net[isd].mean()), 4), short_net_OOS=round(float(short_net[~isd].mean()), 4),
                          t_gross_IS=round(float(gross[isd].mean() / gross[isd].std() * np.sqrt(isd.sum())), 2),
                          t_gross_OOS=round(float(gross[~isd].mean() / gross[~isd].std() * np.sqrt((~isd).sum())), 2)))
H = pd.DataFrame(hour_rows)
res["B2_hour_of_day"] = H.to_dict(orient="records")
res["B2_IS_OOS_corr_of_hourly_means"] = round(float(np.corrcoef(H.gross_IS, H.gross_OOS)[0, 1]), 3)


# ---------------- event helper: follow / fade the first move after a scheduled time
def event_study(dow, t0, t_first, exits, label):
    out = {}
    for ex in exits:
        rows = {"follow": [], "fade": []}
        dts = []
        for d, g in days.items():
            if pd.Timestamp(d).dayofweek != dow:
                continue
            pre, first, end = at(g, t0 - 1 if t0 % 100 else t0 - 41), at(g, t_first), at(g, ex)
            if pre is None or first is None or end is None or first.hhmm > t_first + 5 or pre.hhmm > t0:
                continue
            move = first.mid - pre.mid
            if abs(move) < 0.05:            # ignore tiny first moves
                continue
            dirn = 1 if move > 0 else -1
            rows["follow"].append(trade_pnl(first, end, dirn))
            rows["fade"].append(trade_pnl(first, end, -dirn))
            dts.append(pd.Timestamp(d))
        out[f"exit_{ex}"] = {k: summarize(v, dts) for k, v in rows.items()}
    res[label] = out


event_study(2, 1030, 1032, [1045, 1100, 1200, 1430], "B3_EIA_wednesday_1030")
event_study(1, 1630, 1632, [1700, 1800, 2000], "B4_API_tuesday_1630")

# ---------------- B5 after the daily settlement (14:30) until 17:00: follow the 14:00-14:30 move?
rows, dts = {"follow": [], "fade": []}, []
for d, g in days.items():
    a, b, c = at(g, 1400), at(g, 1431), at(g, 1655)
    if a is None or b is None or c is None or b.hhmm > 1436 or c.hhmm > 1700 or c.hhmm < 1600:
        continue
    mv = b.mid - a.mid
    if abs(mv) < 0.05:
        continue
    k = 1 if mv > 0 else -1
    rows["follow"].append(trade_pnl(b, c, k))
    rows["fade"].append(trade_pnl(b, c, -k))
    dts.append(pd.Timestamp(d))
res["B5_post_settlement"] = {k: summarize(v, dts) for k, v in rows.items()}

# ---------------- B6 Sunday reopen: fade/follow the weekend gap, exit 21:00 / 02:00 / 08:00 next morning
rows = {f"{k}_{e}": [] for k in ("follow", "fade") for e in ("2100", "0200", "0800")}
dts = []
dates_sorted = sorted(days)
for i, d in enumerate(dates_sorted):
    if pd.Timestamp(d).dayofweek != 6:
        continue
    g = days[d]
    first = g.iloc[0]
    if first.jump:
        continue
    prev = [x for x in dates_sorted[max(0, i - 4):i] if pd.Timestamp(x).dayofweek == 4]
    if not prev:
        continue
    fri = days[prev[-1]].iloc[-1]
    gapv = first.mid - fri.mid
    if abs(gapv) < 0.10:
        continue
    k = 1 if gapv > 0 else -1
    e21 = at(g, 2100)
    nxt = days.get(dates_sorted[i + 1]) if i + 1 < len(dates_sorted) else None
    e02 = at(nxt, 200) if nxt is not None else None
    e08 = at(nxt, 800) if nxt is not None else None
    if e21 is None or e02 is None or e08 is None:
        continue
    for e, row in (("2100", e21), ("0200", e02), ("0800", e08)):
        rows[f"follow_{e}"].append(trade_pnl(first, row, k))
        rows[f"fade_{e}"].append(trade_pnl(first, row, -k))
    dts.append(pd.Timestamp(d))
res["B6_sunday_gap"] = {k: summarize(v, dts) for k, v in rows.items()}

# ---------------- B7 big 5-minute moves (> 4x the day's typical 5-min move): follow/fade 15/30/60 min
m5 = m[["mid", "ac", "bc", "jump"]].copy()
m5["r5"] = m5.mid - m5.mid.shift(5)
m5["typ"] = m5.r5.abs().rolling(600, min_periods=300).median().shift(1)
sig = m5[(m5.r5.abs() > 4 * m5.typ) & (~m5.jump) & (m5.typ > 0)]
sig = sig[~sig.index.floor("30min").duplicated()]           # one event per half hour
out7 = {}
for hold in (15, 30, 60):
    rows, dts = {"follow": [], "fade": []}, []
    idx = m5.index
    for t, row in sig.iterrows():
        j = idx.searchsorted(t + pd.Timedelta(minutes=hold))
        if j >= len(idx) or idx[j] - t > pd.Timedelta(minutes=hold + 5):
            continue
        ex = m5.iloc[j]
        k = 1 if row.r5 > 0 else -1
        rows["follow"].append(trade_pnl(row, ex, k))
        rows["fade"].append(trade_pnl(row, ex, -k))
        dts.append(t.tz_localize(None))
    out7[f"hold_{hold}m"] = {k: summarize(v, dts) for k, v in rows.items()}
res["B7_big_5min_moves"] = out7

# ---------------- B8 New York open range 9:00-9:30 breakout, exit 14:30
rows, dts = [], []
for d, g in days.items():
    if pd.Timestamp(d).dayofweek > 4:
        continue
    rng_ = g[(g.hhmm >= 900) & (g.hhmm < 930)]
    rest = g[(g.hhmm >= 930) & (g.hhmm <= 1430)]
    if len(rng_) < 25 or len(rest) < 200:
        continue
    hi, lo = rng_.ah.max(), rng_.bl.min()
    up = rest[rest.ah > hi]
    dn = rest[rest.bl < lo]
    t_up = up.index[0] if len(up) else None
    t_dn = dn.index[0] if len(dn) else None
    if t_up is None and t_dn is None:
        continue
    long_ = t_dn is None or (t_up is not None and t_up < t_dn)
    ent = rest.loc[t_up] if long_ else rest.loc[t_dn]
    rows.append(trade_pnl(ent, rest.iloc[-1], 1 if long_ else -1))
    dts.append(pd.Timestamp(d))
res["B8_NY_open_range_breakout"] = summarize(rows, dts)

json.dump(res, open(os.path.join(OUT, "intraday_micro.json"), "w"), indent=2, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "B2_hour_of_day"}, indent=1, default=str)[:12000])
print(H.to_string(index=False))
