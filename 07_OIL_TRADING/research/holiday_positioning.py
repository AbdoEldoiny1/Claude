"""Is the pre-holiday rise speculators buying back shorts before the exchange closes? Tests of what that would imply.

If shorts are covered so as not to be stuck while NYMEX is shut, the rise should be:
  1) bigger when speculators hold more shorts than usual (CFTC weekly positions, known before the trade):
       legacy report 1986-2026: non-commercial shorts / open interest, and non-commercial net / open interest;
       disaggregated report 2006-2026: managed-money shorts / open interest, and managed-money net / open interest;
     each compared with its own last 3 years (z-score, past data only; a report counts from the Saturday after it);
  2) bigger after a fall in the 10 sessions before (shorts sitting on profits);
  3) bigger when oil is unusually volatile (more risk in being stuck over the closure);
  4) partly given back after the holiday, more so after a big rise (shorts come back): the correlation between
     the pre-holiday return and the next session's return, against the same correlation on all other days.
Fixed cut-offs, nothing fitted: z above/below 0, prior return below/above 0, 20-day volatility above/below its
median of the last year. Difference of means with a label-shuffle p-value (two-sided, 20,000 shuffles), and the
same split in 1986-2005 and 2006-2026. Series: the tradable WTI splice of holiday_effect.py (1986-2026).
    python3 holiday_positioning.py [output.json]     (default results/holiday_positioning.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
src = os.path.join(HERE, "holiday_effect.py")
ns = {"__file__": src}
exec(compile(open(src, encoding="utf-8").read().split("ser, uso, raw, carry = load()")[0], src, "exec"), ns)
ser, uso, raw, carry = ns["load"]()
pre_holiday_days, DATA = ns["pre_holiday_days"], ns["DATA"]
OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ns["OUT"], "holiday_positioning.json")
rng = np.random.default_rng(5)

r = ser["WTI_tradable_splice"]
ph = pre_holiday_days(r.index)
pos = r.index.get_indexer(ph.index)
ev = pd.DataFrame(index=ph.index)
ev["ret"] = r.values[pos]
ev["after"] = [r.iloc[i + 1] if i + 1 < len(r) else np.nan for i in pos]
entry = pd.DatetimeIndex([r.index[i - 1] for i in pos])                # P-1: the day the trade is bought


def z3y(s, weeks=156, min_weeks=52):
    return (s - s.rolling(weeks, min_periods=min_weeks).mean()) / s.rolling(weeks, min_periods=min_weeks).std()


def known_at(weekly, days):
    """Latest weekly value whose report was out before each day (report Tuesday, used from the Saturday after)."""
    w = weekly.dropna()
    w.index = w.index + pd.Timedelta(days=4)
    v = w.reindex(w.index.union(days)).ffill().reindex(days)
    age = pd.Series(days, index=days) - pd.Series(w.index, index=w.index).reindex(w.index.union(days)).ffill().reindex(days)
    return v.where(age <= pd.Timedelta(days=21)).values


leg = pd.read_csv(os.path.join(DATA, "cot_legacy_wti.csv"), parse_dates=["report_date"]).set_index("report_date").sort_index()
dis = pd.read_csv(os.path.join(DATA, "cot_wti.csv"), parse_dates=["report_date"]).set_index("report_date").sort_index()
oi_d = dis.Open_Interest_All
ev["spec_short_z"] = known_at(z3y(leg.nc_short / leg.oi), entry)
ev["spec_net_z"] = known_at(z3y((leg.nc_long - leg.nc_short) / leg.oi), entry)
ev["mm_short_z"] = known_at(z3y(dis.M_Money_Positions_Short_All / oi_d), entry)
ev["mm_net_z"] = known_at(z3y((dis.M_Money_Positions_Long_All - dis.M_Money_Positions_Short_All) / oi_d), entry)
cum = np.log1p(r).cumsum()
ev["prior_10d"] = (cum.shift(1) - cum.shift(11)).reindex(ev.index).values          # P-10 .. P-1, known at entry
vol = r.rolling(20).std()
ev["vol_ratio"] = (vol / vol.rolling(250, min_periods=120).median()).shift(1).reindex(ev.index).values

# (variable, cut-off, which side short covering says should rise more)
TESTS = {
    "spec_short_z": (0.0, "high", "speculators hold more shorts than in the last 3 years (1986-2026)"),
    "spec_net_z": (0.0, "low", "speculators less long / more short than in the last 3 years (1986-2026)"),
    "mm_short_z": (0.0, "high", "hedge funds (managed money) hold more shorts than usual (2007-2026)"),
    "mm_net_z": (0.0, "low", "hedge funds less long / more short than usual (2007-2026)"),
    "prior_10d": (0.0, "low", "oil fell in the 10 sessions before"),
    "vol_ratio": (1.0, "high", "oil more volatile than its median of the last year"),
}


def tstat(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 else np.nan


def split(df, var, cut, side):
    d = df.dropna(subset=[var, "ret"])
    want = (d[var] > cut) if side == "high" else (d[var] < cut)
    a, b = d.ret[want].values, d.ret[~want].values
    if len(a) < 5 or len(b) < 5:
        return dict(n_predicted=int(len(a)), n_other=int(len(b)))
    diff = a.mean() - b.mean()
    allv, k = d.ret.values, len(a)
    sims = np.empty(20000)
    for i in range(len(sims)):
        p = rng.permutation(len(allv))
        sims[i] = allv[p[:k]].mean() - allv[p[k:]].mean()
    return dict(n_predicted=int(k), mean_predicted_pct=round(float(a.mean() * 100), 3), t_predicted=round(tstat(a), 2),
                n_other=int(len(b)), mean_other_pct=round(float(b.mean() * 100), 3), t_other=round(tstat(b), 2),
                diff_pct=round(float(diff * 100), 3), p_two_sided=round(float((np.abs(sims) >= abs(diff)).mean()), 4),
                spearman=round(float(d[var].rank().corr(d.ret.rank()) * (1 if side == "high" else -1)), 3))


res = {"series": "WTI tradable splice (EIA rolled front to 2024-04, USO after)", "events": int(len(ev)),
       "how_to_read": "diff_pct > 0 means the rise is bigger where short covering says it should be; spearman is "
                      "signed the same way (> 0 supports short covering)"}
for var, (cut, side, label) in TESTS.items():
    res[var] = dict(meaning=label, all=split(ev, var, cut, side),
                    y1986_2005=split(ev.loc[:"2005"], var, cut, side), y2006_2026=split(ev.loc["2006":], var, cut, side))

# robustness of the speculator-shorts split ----------------------------------------------------------------------------
share = leg.nc_short / leg.oi
d = ev.dropna(subset=["spec_short_z"])
rob = {}
for part, x in (("all", d), ("y1986_2005", d.loc[:"2005"]), ("y2006_2026", d.loc["2006":])):
    q = pd.qcut(x.spec_short_z, 3, labels=["fewest_shorts", "middle", "most_shorts"])
    rob[f"terciles_{part}"] = {k: dict(n=int(len(g)), mean_pct=round(float(g.ret.mean() * 100), 3))
                               for k, g in x.groupby(q, observed=True)}
for cut in (-1.0, -0.5, 0.0):
    row = {}
    for part, x in (("all", d), ("y1986_2005", d.loc[:"2005"]), ("y2006_2026", d.loc["2006":])):
        lo, hi = x.ret[x.spec_short_z < cut], x.ret[x.spec_short_z >= cut]
        row[part] = dict(below_n=int(len(lo)), below_mean_pct=round(float(lo.mean() * 100), 3),
                         above_n=int(len(hi)), above_mean_pct=round(float(hi.mean() * 100), 3))
    lo, hi = d.spec_short_z < cut, d.spec_short_z >= cut
    w = d.ret.clip(-0.05, 0.05)
    row["trimmed_5pct"] = [round(float(w[lo].mean() * 100), 3), round(float(w[hi].mean() * 100), 3)]
    row["median"] = [round(float(d.ret[lo].median() * 100), 3), round(float(d.ret[hi].median() * 100), 3)]
    row["win"] = [round(float((d.ret[lo] > 0).mean()), 2), round(float((d.ret[hi] > 0).mean()), 2)]
    rob[f"cut_z_{cut}"] = row
for weeks in (52, 104, 156, 260):
    z = known_at(z3y(share, weeks, min(52, weeks)), entry)
    x = ev.assign(z=z).dropna(subset=["z"])
    rob[f"z_window_{weeks}w_diff_pct"] = round(float((x.ret[x.z > 0].mean() - x.ret[x.z <= 0].mean()) * 100), 3)
zall = pd.Series(known_at(z3y(share), r.index), index=r.index).shift(1)          # known at the previous session
nd = pd.DataFrame({"ret": r, "z": zall})[~r.index.isin(ev.index)].dropna()
rob["same_split_on_normal_days_diff_pct"] = {p: round(float((x.ret[x.z > 0].mean() - x.ret[x.z <= 0].mean()) * 100), 3)
                                             for p, x in (("all", nd), ("y1986_2005", nd.loc[:"2005"]),
                                                          ("y2006_2026", nd.loc["2006":]))}
zl = z3y(share).dropna()
rob["latest_report"] = dict(date=str(zl.index[-1].date()), spec_short_share_pct=round(float(share.iloc[-1] * 100), 2),
                            z_3y=round(float(zl.iloc[-1]), 2))
res["spec_short_robustness"] = rob

# 4) given back after the holiday?
ok = ev.dropna(subset=["ret", "after"])
lag = pd.DataFrame({"x": r, "y": r.shift(-1)}).dropna()
normal = lag[~lag.index.isin(ev.index)]
res["given_back_after_holiday"] = dict(
    mean_after_pct=round(float(ok.after.mean() * 100), 3), t_after=round(tstat(ok.after), 2),
    corr_pre_vs_after=round(float(ok.ret.corr(ok.after)), 3), corr_on_other_days=round(float(normal.x.corr(normal.y)), 3),
    after_big_rise_pct=round(float(ok.after[ok.ret > ok.ret.median()].mean() * 100), 3),
    after_small_rise_pct=round(float(ok.after[ok.ret <= ok.ret.median()].mean() * 100), 3),
    y1986_2005_corr=round(float(ok.loc[:"2005"].ret.corr(ok.loc[:"2005"].after)), 3),
    y2006_2026_corr=round(float(ok.loc["2006":].ret.corr(ok.loc["2006":].after)), 3))
sims = np.array([np.corrcoef(ok.ret.values, rng.permutation(ok.after.values))[0, 1] for _ in range(20000)])
res["given_back_after_holiday"]["p_corr_below"] = round(float((sims <= res["given_back_after_holiday"]["corr_pre_vs_after"]).mean()), 4)

os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1)
for var in TESTS:
    v = res[var]
    print(f"== {var}: {v['meaning']}")
    for part in ("all", "y1986_2005", "y2006_2026"):
        s = v[part]
        print(f"   {part:11s} predicted n={s.get('n_predicted')} {s.get('mean_predicted_pct')}% (t {s.get('t_predicted')}) |"
              f" other n={s.get('n_other')} {s.get('mean_other_pct')}% (t {s.get('t_other')}) | diff {s.get('diff_pct')}"
              f" p={s.get('p_two_sided')} rho={s.get('spearman')}")
print("== given back:", res["given_back_after_holiday"])
print("== robustness:", json.dumps(res["spec_short_robustness"]))
