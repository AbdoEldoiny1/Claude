"""Phase B (hourly): intraday 'small edges' on the WTI CFD itself, with REAL bid/ask, 2018-2026.

Data: Dukascopy hourly BID and ASK candles of LIGHTCMDUSD (the CFD), from duka_hourly.py.
    python3 intraday_hourly.py <folder with LIGHTCMDUSD_H1.parquet> [output.json]   (roll gaps go to cfd_roll_gaps<suffix>.csv next to it)
Preview on Yahoo's hourly front future (2024-07 on; no bid/ask, so an assumed 0.05% spread; split in the middle;
the two sessions around each contract switch are removed):
    python3 intraday_hourly.py --yahoo ../data/CLF_1h.csv [output.json]
    python3 intraday_hourly.py <folder> [output.json] --continuous   for a CFD whose price has no contract-switch jumps
        (Exness USOIL, see exness_price_construction.py): the roll search still runs and is reported, nothing is removed.
Times are New York time. A long buys at the ASK and sells at the BID (the real spread of that hour).
Split: IS 2018-2022, OOS 2023-2026. 2020-03-15 .. 2020-06-15 (negative prices) is left out everywhere.

  H6  first, because everything else depends on it: how the CFD rolls. The CFD follows one futures contract and
      switches to the next one before expiry; if the switch shows up as a price gap, that gap is not a market move
      and must be kept out of every return. Found by matching each candidate gap with the real gap between the
      first two contracts (EIA C2/C1, to 2024-04), learning the timing rule, applying it to the later years, and
      checking those against Yahoo's hourly front contract (2024-07 on).
  H1  spread by hour of day (what one trade costs, by time)
  H2  hour-of-day drift: is any hour reliably up or down after the spread? (family-wise null over all hours)
  H3  trading sessions: Asia 18-02, London 02-08, New York 08-12, New York afternoon 12-17
  H4  Sunday reopen gap: follow or fade it for 1 / 3 / 6 / 14 hours
  H5  pre-holiday day, window by window (~80 events) vs every other day: where does the rise happen, and is it
      still there after the real spread? Includes the exact trade signal_today.py prints (P-1 14:00 -> P 14:00).
  H7  report days. EIA inventory report (Wednesday 10:30): the 10:00 bar holds the first reaction; then follow it or
      fade it from 11:00 to 12:00 / 14:00 / 17:00. API report (Tuesday 16:30): the 16:00 bar holds the reaction;
      follow or fade it from the 18:00 reopen to 10:00 Wednesday (before EIA). Weeks with a federal holiday on
      Monday-Wednesday are left out (the reports move). Control: the same hours on the other weekdays.
      The side (follow or fade) is chosen on IS and tested on OOS.
  H8  intraday momentum, published for crude oil futures (the first part of the New York day predicts the last part
      before the settlement). Signals: previous session 14:00 -> 10:00 today, and the 09:00 bar alone. Trades:
      12:00 -> 14:00, 13:00 -> 14:00 (the hour before the 14:28-14:30 settlement), 14:00 -> 15:00. Side chosen on IS.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays, pre_holiday_days  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAHOO = "--yahoo" in sys.argv
CONTINUOUS = "--continuous" in sys.argv                             # a CFD price with no contract-switch jumps (Exness)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SRC = ARGS[0] if ARGS else "."
OUT = ARGS[1] if len(ARGS) > 1 else os.path.join(ROOT, "results", "intraday_yahoo_preview.json" if YAHOO else "intraday_hourly.json")
NY = "America/New_York"
SKIP = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-16"))
N_NULL = 2000
HALF_ASSUMED = 0.00025                                              # Yahoo preview: half of an assumed 0.05% spread
rng = np.random.default_rng(13)
tt = lambda x: float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(len(x))) if len(x) > 2 else float("nan")
r2 = lambda v, k=3: None if v is None or not np.isfinite(v) else round(float(v), k)

# ------------------------------------------------------------------------------------------- load
if YAHOO:
    y = pd.read_csv(SRC, index_col=0)
    y.index = pd.to_datetime(y.index, utc=True)
    y = y[~y.index.duplicated()].sort_index().dropna(subset=["Open", "High", "Low", "Close"])
    h = pd.DataFrame(index=y.index.tz_convert(NY))
    for side, sg in (("b", -1.0), ("a", 1.0)):
        for k, c in (("o", "Open"), ("c", "Close"), ("l", "Low"), ("h", "High")):
            h[side + k] = y[c].values * (1 + sg * HALF_ASSUMED)
else:
    h = pd.read_parquet(os.path.join(SRC, "LIGHTCMDUSD_H1.parquet"))
    h["ts"] = pd.to_datetime(h.ts).dt.tz_localize("UTC").dt.tz_convert(NY)
    h = h.drop_duplicates("ts").sort_values("ts").set_index("ts")
h["mo"], h["mc"] = (h.bo + h.ao) / 2, (h.bc + h.ac) / 2
h["spr"] = h.ac - h.bc
naive = h.index.tz_localize(None)                                   # New York wall-clock time
CUT = (naive[0] + (naive[-1] - naive[0]) / 2).normalize() if YAHOO else pd.Timestamp("2023-01-01")
h["hour"] = naive.hour
h["sess"] = (naive + pd.Timedelta(hours=6)).normalize()             # 18:00 opens the next day's session
glog = np.log(h.mo.values / np.r_[np.nan, h.mc.values[:-1]])        # gap between a bar's open and the last close
brk = np.r_[True, np.diff(naive.values).astype("timedelta64[m]").astype(int) > 120]
bad = np.asarray((naive >= SKIP[0]) & (naive < SKIP[1]))
HOL = nymex_holidays("2016-01-01", "2027-12-31").index
tdays = pd.bdate_range("2016-01-01", "2027-06-30")
tdays = tdays[~tdays.isin(HOL)]
LABEL = "Dukascopy LIGHTCMDUSD hourly bid/ask"
if not YAHOO and os.path.exists(os.path.join(SRC, "SOURCE")):                # e.g. exness_ticks.py writes its own label
    LABEL = open(os.path.join(SRC, "SOURCE")).read().strip()
res = {"data": dict(source="Yahoo CL=F hourly (preview, assumed 0.05% spread)" if YAHOO else LABEL,
                    first=str(h.index[0]), last=str(h.index[-1]), bars=int(len(h)), IS_OOS_split=str(CUT.date()),
                    median_spread_usd=r2(h.spr.median(), 4), median_spread_pct=r2((h.spr / h.mc).median() * 100, 4))}

# ------------------------------------------------------------------------------- H6 roll detection
LTD = []                                                            # WTI last trading days (CME rule)
for per in pd.period_range(naive[0], naive[-1], freq="M"):
    d25 = pd.Timestamp(per.year, per.month, 25)
    prior = tdays[tdays < d25]
    LTD.append(prior[-3] if d25 in tdays else prior[-4])

if YAHOO:                                                           # Yahoo's front future switches after expiry
    roll_sess = set(LTD) | {tdays[tdays.get_loc(L) + 1] for L in LTD}
    bad = bad | np.asarray(h.sess.isin(roll_sess))
    roll_bars = []
    res["H6_roll"] = dict(yahoo_mode="the front future switches contract after each last trading day; "
                                     "that session and the next one are removed from every test")
else:
    raw = pd.read_csv(os.path.join(ROOT, "data", "eia", "eia_curve_spot.csv"), index_col=0, parse_dates=True).sort_index()
    cv = raw[["RCLC1", "RCLC2"]].dropna()
    cv = cv[(cv.RCLC1 > 0) & (cv.RCLC2 > 0)]
    e_day = np.log(cv.RCLC2 / cv.RCLC1)                             # the gap if the CFD moves from contract 1 to 2
    e_idx = e_day.index.values

    def expected_gap(times):
        known = times - pd.Timedelta(hours=15)                      # a settlement (14:30) is known from 15:00 on
        p = e_day.index.searchsorted(known, side="right") - 1
        ok = (p >= 0) & ((known.values - e_idx[p.clip(0)]) <= np.timedelta64(5, "D"))
        return np.where(ok, e_day.values[p.clip(0)], np.nan)

    def qualifies(g, e):
        return np.isfinite(e) & (np.abs(e) >= 0.0025) & (np.sign(g) == np.sign(e)) & (np.abs(g - e) <= 0.35 * np.abs(e) + 0.001)

    # The switch can fall between two bars (it shows as a gap: previous close -> open) or inside one bar (previous
    # close -> close of that bar, with that hour's own move as noise). Both are searched.
    MEAS = {"between_bars": glog, "inside_bar": np.log(h.mc.values / np.r_[np.nan, h.mc.values[:-1]])}

    def rule_bar(L, k, sh, x):
        """The bar with the biggest move in the 2 hours from 'sh' hours into the session k trading days before L
        (2 hours, so a switch at a fixed UTC time is still caught when New York changes clocks)."""
        p = tdays.get_loc(L) - k
        t0 = tdays[p] - pd.Timedelta(hours=6) + pd.Timedelta(hours=sh)
        j0, j1 = naive.searchsorted(t0), naive.searchsorted(t0 + pd.Timedelta(hours=2))
        if j1 <= j0 or bad[j0:j1].any():
            return None
        return int(j0 + np.argmax(np.abs(np.nan_to_num(x[j0:j1]))))

    cyc = [L for L in LTD if naive[0] + pd.Timedelta(days=20) < L < naive[-1] - pd.Timedelta(days=2)
           and not (SKIP[0] - pd.Timedelta(days=20) <= L < SKIP[1] + pd.Timedelta(days=20))]
    e_cyc = {L: expected_gap(pd.DatetimeIndex([L - pd.Timedelta(days=3)]))[0] for L in cyc}
    testable = [L for L in cyc if np.isfinite(e_cyc[L]) and abs(e_cyc[L]) >= 0.0025]
    score = []
    for typ, x in MEAS.items():                                     # which (type, day, hour) rule fits the real gaps?
        for k in range(-1, 11):
            for sh in range(0, 23):
                pr = [(x[j], expected_gap(naive[[j]])[0]) for L in testable if (j := rule_bar(L, k, sh, x)) is not None]
                pr = np.array([q for q in pr if np.isfinite(q[0]) and np.isfinite(q[1])]).reshape(-1, 2)
                if len(pr) < 10 or pr[:, 0].std() == 0:
                    continue
                c = np.corrcoef(pr[:, 0], pr[:, 1])[0, 1]
                score.append(dict(type=typ, k=k, sh=sh, n=len(pr), corr=c, slope=np.polyfit(pr[:, 1], pr[:, 0], 1)[0],
                                  matched=int(qualifies(pr[:, 0], pr[:, 1]).sum())))
    SC = pd.DataFrame(score).sort_values("corr", ascending=False).reset_index(drop=True)
    top = SC.iloc[0] if len(SC) else None
    use_rule = top is not None and top["corr"] >= 0.6 and 0.5 <= top["slope"] <= 1.5
    roll_bars, M, GAPS = [], [], []
    for L in cyc:
        if use_rule:
            j = rule_bar(L, int(top.k), int(top.sh), MEAS[top.type])
            if j is not None:
                roll_bars.append(j)
                GAPS.append((L.date(), naive[j], float(MEAS[top.type][j]), float(expected_gap(naive[[j]])[0])))
                if L in testable:
                    M.append((MEAS[top.type][j], expected_gap(naive[[j]])[0]))
        elif L in testable:                                         # no clear rule: drop every bar that looks like it
            sel = np.flatnonzero((naive > L - pd.Timedelta(days=16)) & (naive <= L + pd.Timedelta(days=1, hours=18)) & ~bad)
            q = sel[qualifies(glog[sel], expected_gap(naive[sel]))]
            roll_bars += [int(j) for j in q]
    M = np.array(M).reshape(-1, 2)
    # one row per contract roll: the gap is log(next contract / expiring one), a monthly reading of the curve
    pd.DataFrame(GAPS, columns=["last_trading_day", "roll_bar_new_york", "gap_log", "eia_c2_c1_log"]).to_csv(
        os.path.join(os.path.dirname(os.path.abspath(OUT)), "cfd_roll_gaps" + (lambda s: s[len("intraday_hourly"):] if s.startswith("intraday_hourly") else "_" + s)(os.path.splitext(os.path.basename(OUT))[0]) + ".csv"), index=False)

    yahoo = {}
    try:                                                            # later years: CFD vs Yahoo's hourly front contract
        y = pd.read_csv(os.path.join(ROOT, "data", "CLF_1h.csv"), index_col=0)
        y.index = pd.to_datetime(y.index, utc=True).tz_convert(NY).tz_localize(None)
        yc = np.log(y.Close[~y.index.duplicated()])

        def dlog(j):
            if j < 1 or naive[j] not in yc.index or naive[j - 1] not in yc.index:
                return np.nan
            return np.log(h.mc.iloc[j] / h.mc.iloc[j - 1]) - (yc[naive[j]] - yc[naive[j - 1]])

        late = [j for j in roll_bars if naive[j] >= yc.index[0]]
        pool = np.flatnonzero((h.hour.values == 18) & ~bad & np.asarray(naive >= yc.index[0]))   # other 18:00 reopens
        pool = np.setdiff1d(pool, roll_bars)
        other = rng.choice(pool, min(300, len(pool)), replace=False) if len(pool) else []
        a, b = np.array([dlog(j) for j in late]), np.array([dlog(j) for j in other])
        yahoo = dict(n_roll_bars=int(np.isfinite(a).sum()), median_abs_move_vs_yahoo_at_roll_pct=r2(np.nanmedian(np.abs(a)) * 100),
                     median_abs_move_vs_yahoo_other_reopens_pct=r2(np.nanmedian(np.abs(b)) * 100))
    except (OSError, ValueError, KeyError) as ex:
        yahoo = dict(error=type(ex).__name__)

    rule_row = lambda r: dict(where=r.type, trading_days_before_last_trading_day=int(r.k), new_york_hour=int((r.sh + 18) % 24),
                             n=int(r.n), corr_with_C2_C1_gap=r2(r["corr"], 3), slope=r2(r.slope, 2), matched=int(r.matched))
    res["H6_roll"] = dict(
        cycles=int(len(cyc)), testable_cycles=int(len(testable)),
        best_rule=None if top is None else rule_row(top),
        runner_up_rules=[rule_row(r) for _, r in SC.iloc[1:4].iterrows()],
        rule_applied=bool(use_rule), roll_bars_removed=int(len(set(roll_bars))),
        verdict=("the CFD price jumps at each roll by the C2/C1 gap, on a fixed schedule; those bars are kept out of all returns"
                 if use_rule else "no consistent roll schedule found; only bars that look like a roll gap are removed"),
        median_abs_gap_pct=r2(np.nanmedian(np.abs(M[:, 0])) * 100, 3) if len(M) else None,
        yahoo_check_2024_on=yahoo)
if CONTINUOUS and not YAHOO:                                        # exness_price_construction.py: the price slides
    res["H6_roll"]["continuous_source"] = (f"--continuous: no bar removed (the {len(set(roll_bars))} bars the search flagged are "
                                           "market moves; this CFD price slides between contracts with no jump)")
    roll_bars = []
h["jump"] = False
h.iloc[roll_bars, h.columns.get_loc("jump")] = True
excl = h.jump.values | bad

# ------------------------------------------------------------------------------- H1 spread by hour
res["H1_median_spread_pct_by_NY_hour"] = ("assumed 0.05% (Yahoo has no bid/ask)" if YAHOO else
                                          {int(k): r2(v, 4) for k, v in (h.spr / h.mc * 100)[~bad].groupby(h.hour[~bad]).median().items()})

# ------------------------------------------------------------------------------- H2 hour of day
gross = np.where(excl, np.nan, h.mc.values / h.mo.values - 1)
cost = ((h.ac - h.bc + h.ao - h.bo) / 2 / h.mo).values             # one spread per round trip (avg of entry & exit)
IS = np.asarray(naive < CUT)
hours = h.hour.values
HRS = sorted(set(hours))
idx_is = {k: np.flatnonzero((hours == k) & IS) for k in HRS}
idx_os = {k: np.flatnonzero((hours == k) & ~IS) for k in HRS}


def hour_table(g):
    out = []
    for k in HRS:
        a, ib = g[idx_is[k]], idx_os[k]
        a = a[np.isfinite(a)]
        b = g[ib]
        f = np.isfinite(b)
        if len(a) < 50 or f.sum() < 50:
            out.append((k, np.nan, np.nan, np.nan))
            continue
        side = 1.0 if a.mean() > 0 else -1.0
        out.append((k, tt(a), tt(b[f] * side), tt(b[f] * side - cost[ib][f])))
    return np.array(out)


real = hour_table(gross)
offs = [o for o in rng.integers(500, len(gross) - 500, N_NULL * 2) if o % 23 and o % 24][:N_NULL]
best = np.array([np.nanmax(hour_table(np.roll(gross, o))[:, 3]) for o in offs])
res["H2_hour_of_day"] = [dict(hour=int(r[0]), IS_t=r2(r[1], 2), OOS_t_IS_side=r2(r[2], 2), OOS_net_t=r2(r[3], 2),
                              p_family=r2((best >= r[3]).mean(), 3) if np.isfinite(r[3]) else None) for r in real]
res["H2_null_best_OOS_net_t_95pct"] = r2(np.quantile(best, .95), 2)

# ------------------------------------------------------------------------------- H3 sessions
sess_mask = {"Asia_18_02": (hours >= 18) | (hours < 2), "London_02_08": (hours >= 2) & (hours < 8),
             "NY_08_12": (hours >= 8) & (hours < 12), "NY_12_17": (hours >= 12) & (hours < 17)}
logr = pd.Series(np.where(excl, np.nan, np.log(h.mc.values / h.mo.values)), index=h.sess.values)
res["H3_sessions"] = {}
for k, m in sess_mask.items():
    d = logr[m].groupby(level=0).sum(min_count=1).dropna()
    c = pd.Series(cost[m], index=h.sess.values[m]).groupby(level=0).agg(lambda v: (v.iloc[0] + v.iloc[-1]) / 2)
    res["H3_sessions"][k] = dict(IS_mean_pct=r2(d[d.index < CUT].mean() * 100, 4), IS_t=r2(tt(d[d.index < CUT]), 2),
                                 OOS_mean_pct=r2(d[d.index >= CUT].mean() * 100, 4), OOS_t=r2(tt(d[d.index >= CUT]), 2),
                                 median_cost_pct=r2(c.median() * 100, 4))

# ------------------------------------------------------------------------------- H4 Sunday reopen gap
rows = []
for i in np.flatnonzero(brk & (naive.dayofweek == 6)):
    if i < 1 or excl[i] or abs(glog[i]) < 0.001:
        continue
    k = 1 if glog[i] > 0 else -1
    row = dict(ts=naive[i], gap=glog[i])
    for hold in (1, 3, 6, 14):
        j = i + hold - 1
        if j >= len(h) or naive[j] - naive[i] > pd.Timedelta(hours=hold + 2) or excl[i + 1:j + 1].any():
            continue
        ent, ex = h.iloc[i], h.iloc[j]
        up, down = (ex.bc - ent.ao) / ent.mo, (ent.bo - ex.ac) / ent.mo     # long / short, each net of the spread
        row[f"follow_{hold}h"], row[f"fade_{hold}h"] = (up, down) if k > 0 else (down, up)
    rows.append(row)
S = pd.DataFrame(rows, columns=["ts", "gap"] + [f"{a}_{b}h" for b in (1, 3, 6, 14) for a in ("follow", "fade")]).set_index("ts")
res["H4_sunday_gap"] = {"n": int(len(S)), "mean_abs_gap_pct": r2(S.gap.abs().mean() * 100) if len(S) else None}
for c in [c for c in S.columns if c != "gap" and S[c].notna().sum() > 20]:
    x = S[c].dropna()
    res["H4_sunday_gap"][c] = dict(IS_mean_pct=r2(x[x.index < CUT].mean() * 100), IS_t=r2(tt(x[x.index < CUT]), 2),
                                   OOS_mean_pct=r2(x[x.index >= CUT].mean() * 100), OOS_t=r2(tt(x[x.index >= CUT]), 2))

# ------------------------------------------------------------------------------- H5 pre-holiday windows
days = pd.DatetimeIndex(sorted(set(h.sess.values[(hours == 13) & (naive.dayofweek < 5) & ~bad])))
days = days[~days.isin(HOL)]
pre = pre_holiday_days(days)
bar_end = (naive + pd.Timedelta(hours=1)).values
sess_v = h.sess.values


def price_at(t):
    """The last bar that ends at or before t, in the same session, at most 4 hours earlier (handles early closes)."""
    j = bar_end.searchsorted(np.datetime64(t), side="right") - 1
    if j < 0 or np.datetime64(t) - bar_end[j] > np.timedelta64(4, "h") or sess_v[j] != np.datetime64((t + pd.Timedelta(hours=6)).normalize()):
        return None
    return j


WINDOWS = {"signal_trade (P-1 14:00 -> P 14:00)": (-1, 14, 0, 14), "close_to_close (P-1 17:00 -> P 17:00)": (-1, 17, 0, 17),
           "after_settle (P-1 14:00 -> P-1 17:00)": (-1, 14, -1, 17), "overnight (P-1 17:00 -> P 09:00)": (-1, 17, 0, 9),
           "daytime (P 09:00 -> P 14:00)": (0, 9, 0, 14), "last_hours (P 11:00 -> P 14:00)": (0, 11, 0, 14)}


def window_returns(day_list):
    out = {k: [] for k in WINDOWS}
    for d in day_list:
        p = tdays.get_loc(d)
        prev = tdays[p - 1]
        for k, (d0, h0, d1, h1) in WINDOWS.items():
            a = price_at((prev if d0 < 0 else d) + pd.Timedelta(hours=h0))
            b = price_at((prev if d1 < 0 else d) + pd.Timedelta(hours=h1))
            if a is None or b is None or b <= a or excl[a + 1:b + 1].any():
                continue
            out[k].append(((h.bc.iloc[b] - h.ac.iloc[a]) / h.mc.iloc[a], d))   # long: buy the ask, sell the bid
    return out


pw = window_returns(pre.index)
cw = window_returns([d for d in days if d not in pre.index])
res["H5_pre_holiday_windows_net_of_spread"] = {}
for k in WINDOWS:
    x, xd = np.array([v for v, _ in pw[k]]), pd.DatetimeIndex([d for _, d in pw[k]])
    c = np.array([v for v, _ in cw[k]])
    if len(x) < 5:
        continue
    sims = np.array([rng.choice(c, len(x), replace=False).mean() for _ in range(5000)])
    res["H5_pre_holiday_windows_net_of_spread"][k] = dict(
        n=int(len(x)), mean_pct=r2(x.mean() * 100), win=r2((x > 0).mean(), 2), t=r2(tt(x), 2),
        p_vs_other_days=r2((sims >= x.mean()).mean(), 4),
        IS_mean_pct=r2(x[xd < CUT].mean() * 100) if (xd < CUT).any() else None,
        OOS_mean_pct=r2(x[xd >= CUT].mean() * 100) if (xd >= CUT).any() else None,
        other_days_n=int(len(c)), other_days_mean_pct=r2(c.mean() * 100))

# ------------------------------------------------------------------------------- H7 report days (EIA, API)
fed = USFederalHolidayCalendar().holidays("2016-01-01", "2027-12-31")
monday = lambda d: (pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).dayofweek)).normalize()
moved = {monday(d) for d in fed if d.dayofweek <= 2}                # a holiday on Mon-Wed moves both reports
at = {}
for j, key in enumerate(zip(h.sess, hours)):
    at.setdefault(key, j)
bo_, bc_, ao_, ac_, mo_, mc_ = (h[c].values for c in ("bo", "bc", "ao", "ac", "mo", "mc"))
sessions = pd.DatetimeIndex(sorted(set(h.sess)))
sessions = sessions[~sessions.isin(HOL) & ~sessions.normalize().map(monday).isin(moved)]


def trade(j_in, j_out, direction):
    """Enter at the open of bar j_in, leave at the close of bar j_out, net of the spread (+1 long, -1 short)."""
    if direction > 0:
        return (bc_[j_out] - ao_[j_in]) / mo_[j_in]
    return (bo_[j_in] - ac_[j_out]) / mo_[j_in]


def report_table(day_list, react, legs):
    """react: (session offset, hour) of the reaction bar; legs: name -> ((offset, hour) entry bar, (offset, hour) exit bar).
    Offsets count sessions from the report day (0 = that day, 1 = the next session)."""
    rows = []
    for d in day_list:
        p = sessions.searchsorted(d)
        ses = lambda off: sessions[p + off] if p + off < len(sessions) else None
        jr = at.get((d, react[1])) if react[0] == 0 else None
        if jr is None or excl[jr]:
            continue
        move = np.log(mc_[jr] / mo_[jr])
        row = dict(day=d, move=move)
        for name, ((o_in, h_in), (o_out, h_out)) in legs.items():
            si, so = ses(o_in), ses(o_out)
            ji = at.get((si, h_in)) if si is not None else None
            jo = at.get((so, h_out)) if so is not None else None
            if ji is None or jo is None or jo < ji or ji <= jr or excl[jr:jo + 1].any() or naive[jo] - naive[jr] > pd.Timedelta(hours=30):
                continue
            s = 1 if move > 0 else -1
            row["follow_" + name], row["fade_" + name] = trade(ji, jo, s), trade(ji, jo, -s)
        rows.append(row)
    return pd.DataFrame(rows).set_index("day") if rows else pd.DataFrame()


def summarize(df, legs):
    if df.empty:
        return {"n": 0}
    out = {"n": int(len(df)), "median_abs_reaction_pct": r2(df.move.abs().median() * 100)}
    big = df.move.abs() >= df.move[df.index < CUT].abs().median()
    for name in legs:
        for side in ("follow", "fade"):
            c = f"{side}_{name}"
            if c not in df:
                continue
            x = df[c].dropna()
            a, b = x[x.index < CUT], x[x.index >= CUT]
            xb = df.loc[big, c].dropna()
            out[c] = dict(IS_mean_pct=r2(a.mean() * 100), IS_t=r2(tt(a.values), 2), OOS_mean_pct=r2(b.mean() * 100),
                          OOS_t=r2(tt(b.values), 2), OOS_big_reactions_mean_pct=r2(xb[xb.index >= CUT].mean() * 100))
        f, g = out.get(f"follow_{name}"), out.get(f"fade_{name}")
        if f and g and f["IS_mean_pct"] is not None and g["IS_mean_pct"] is not None:
            pick = "follow" if f["IS_mean_pct"] >= g["IS_mean_pct"] else "fade"
            out[f"chosen_on_IS_{name}"] = dict(side=pick, OOS_mean_pct=out[f"{pick}_{name}"]["OOS_mean_pct"],
                                               OOS_t=out[f"{pick}_{name}"]["OOS_t"])
    return out


EIA_LEGS = {"11_to_12": ((0, 11), (0, 11)), "11_to_14": ((0, 11), (0, 13)), "11_to_17": ((0, 11), (0, 16))}
API_LEGS = {"18_to_10": ((1, 18), (1, 9))}                         # Tuesday 18:00 reopen -> Wednesday 10:00
wd = sessions.dayofweek
res["H7_EIA_wednesday_10_30"] = summarize(report_table(sessions[wd == 2], (0, 10), EIA_LEGS), EIA_LEGS)
res["H7_EIA_control_tue_thu"] = summarize(report_table(sessions[(wd == 1) | (wd == 3)], (0, 10), EIA_LEGS), EIA_LEGS)
res["H7_API_tuesday_16_30"] = summarize(report_table(sessions[wd == 1], (0, 16), API_LEGS), API_LEGS)
res["H7_API_control_mon_wed_thu"] = summarize(report_table(sessions[(wd == 0) | (wd == 2) | (wd == 3)], (0, 16), API_LEGS), API_LEGS)

# ------------------------------------------------------------------------------- H8 intraday momentum
sess_all = pd.DatetimeIndex(sorted(set(h.sess)))
sess_all = sess_all[~sess_all.isin(HOL)]
SIGS = {"prev14_to_10": lambda jp, j9: np.log(mc_[j9] / mc_[jp]), "first_hour_9_to_10": lambda jp, j9: np.log(mc_[j9] / mo_[j9])}
TRADES = {"12_to_14": (12, 13), "13_to_14": (13, 13), "14_to_15": (14, 14)}       # (entry bar, exit bar)
rows = []
for p in range(1, len(sess_all)):
    d, prev = sess_all[p], sess_all[p - 1]
    jp, j9 = at.get((prev, 13)), at.get((d, 9))
    if jp is None or j9 is None or naive[j9] - naive[jp] > pd.Timedelta(hours=96):
        continue
    row = dict(day=d, wed=d.dayofweek == 2)
    for s_name, f in SIGS.items():
        s = f(jp, j9)
        row[s_name] = s
        for t_name, (h_in, h_out) in TRADES.items():
            ji, jo = at.get((d, h_in)), at.get((d, h_out))
            if ji is None or jo is None or jo < ji or ji <= j9 or excl[jp:jo + 1].any() or not np.isfinite(s) or s == 0:
                continue
            k = 1 if s > 0 else -1
            raw = np.log(mc_[jo] / mo_[ji])
            row[f"{s_name}|{t_name}|raw"], row[f"{s_name}|{t_name}|gross"] = raw, raw * k
            row[f"{s_name}|{t_name}|follow"], row[f"{s_name}|{t_name}|fade"] = trade(ji, jo, k), trade(ji, jo, -k)
    rows.append(row)
M8 = pd.DataFrame(rows).set_index("day") if rows else pd.DataFrame()
res["H8_intraday_momentum"] = {"n_days": int(len(M8))}
nz = lambda s: s.dropna().values
for s_name in SIGS:
    for t_name in TRADES:
        key = f"{s_name}|{t_name}"
        if f"{key}|follow" not in M8:
            continue
        isd, osd = M8.index < CUT, M8.index >= CUT
        fo, fa, g = M8[f"{key}|follow"], M8[f"{key}|fade"], M8[f"{key}|gross"]
        pick = "follow" if np.nanmean(fo[isd]) >= np.nanmean(fa[isd]) else "fade"
        x = M8[f"{key}|{pick}"]
        cc = M8[[s_name, f"{key}|raw"]].dropna()
        res["H8_intraday_momentum"][key] = dict(
            corr_IS=r2(cc[cc.index < CUT].corr().iloc[0, 1]), corr_OOS=r2(cc[cc.index >= CUT].corr().iloc[0, 1]),
            gross_follow_IS_pct=r2(np.nanmean(g[isd]) * 100), gross_follow_OOS_pct=r2(np.nanmean(g[osd]) * 100),
            chosen_on_IS=pick, IS_net_pct=r2(np.nanmean(x[isd]) * 100), IS_net_t=r2(tt(nz(x[isd])), 2),
            OOS_net_pct=r2(np.nanmean(x[osd]) * 100), OOS_net_t=r2(tt(nz(x[osd])), 2),
            OOS_net_wednesdays_pct=r2(np.nanmean(x[osd & M8.wed.values]) * 100), n_OOS=int(np.isfinite(x[osd]).sum()))

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "H2_hour_of_day"}, indent=1, default=str)[:9000])
print(pd.DataFrame(res["H2_hour_of_day"]).to_string(index=False))
