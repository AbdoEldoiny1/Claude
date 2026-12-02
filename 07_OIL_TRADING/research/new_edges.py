"""New information sources for oil, tested the same strict way as everything else.

Sources never used before in this lab:
  - CFTC Commitments of Traders: managed-money (hedge fund) positioning, weekly, 2006-2026
  - OVX, the crude-oil fear index, 2007-2026
  - the US dollar index (DXY)
  - the 3-2-1 refinery crack spread (gasoline + heating oil vs crude)
  - the futures-curve carry (EIA C1 vs C2, to April 2024) and momentum, for comparison

Design, fixed before looking at any result:
  - one decision per week: the signal uses only data public before Monday's open;
    hold USO from Monday's open to the next Monday's open. USO holds rolled WTI
    futures, so its return is a clean proxy for what an oil CFD earns (no
    continuous-contract roll gaps).
  - choose on 2006-2015 (IS), judge on 2016-2026 (OOS).
  - costs: 0.035% per unit of position change (half of a 0.05 $/bbl spread) and
    0.10% per week while a position is open (swap).
  - COT is used only from the Monday after its Friday release; weeks hit by US
    government shutdowns (reports published late) are flat.
  - significance: every signal's OOS t is compared with the MAXIMUM OOS t that all
    the signals reach when they are circularly shifted against returns, which
    destroys any real relation but keeps each series' own autocorrelation. The
    combination is tested the same way, re-running its selection inside each shift.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results")
CUT = pd.Timestamp("2016-01-01")
HALF_SPREAD = 0.00035
SWAP_WEEK = 0.0010
N_NULL = 2000
SHUTDOWNS = [("2013-10-01", "2013-11-04"), ("2018-12-22", "2019-03-11"), ("2025-10-01", "2026-01-12")]
rng = np.random.default_rng(11)


def rd(name, col="Close"):
    d = pd.read_csv(os.path.join(DATA, name), parse_dates=["Date"]).set_index("Date").sort_index()
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)
    return d[col].astype(float)


def asof_before(series, entries, max_age_days=10, strict=True):
    """Value of a series at its last observation strictly before each entry date."""
    s = series.dropna()
    side = "left" if strict else "right"
    idx = s.index.searchsorted(entries, side=side) - 1
    ok = idx >= 0
    vals = np.full(len(entries), np.nan)
    vals[ok] = s.values[idx[ok]]
    last = np.full(len(entries), np.datetime64("NaT"), dtype="datetime64[ns]")
    last[ok] = s.index.values[idx[ok]]
    stale = (entries.values - last) > np.timedelta64(max_age_days, "D")
    vals[stale] = np.nan
    return pd.Series(vals, index=entries)


# ---------------------------------------------------------------- weekly frame
uso_open, uso_close = rd("USO_1d.csv", "Open"), rd("USO_1d.csv", "Close")
days = uso_open.index
iso = days.isocalendar()
entries = pd.DatetimeIndex(pd.Series(days, index=days).groupby([iso.year.values, iso.week.values]).min().sort_values().values)
op = uso_open.reindex(entries)
ret = (op.shift(-1) / op - 1).dropna()
entries = ret.index

# ---------------------------------------------------------------- features
# COT: managed-money net position as a share of open interest
cot = pd.read_csv(os.path.join(DATA, "cot_wti.csv"), parse_dates=["report_date"]).sort_values("report_date")
mm = ((cot.M_Money_Positions_Long_All - cot.M_Money_Positions_Short_All) / cot.Open_Interest_All).values
mm = pd.Series(mm, index=cot.report_date + pd.Timedelta(days=4))       # usable from the Saturday after Friday's release
mm_z = (mm - mm.rolling(156, min_periods=104).mean()) / mm.rolling(156, min_periods=104).std()
mm_d4 = mm - mm.shift(4)
cot_z = asof_before(mm_z, entries, 14, strict=False)
cot_d4 = asof_before(mm_d4, entries, 14, strict=False)
shut = np.zeros(len(entries), bool)
for a, b in SHUTDOWNS:
    shut |= (entries >= pd.Timestamp(a)) & (entries <= pd.Timestamp(b))
cot_z[shut] = np.nan
cot_d4[shut] = np.nan

# OVX percentile within the past year
ovx = rd("OVX_1d.csv")
ovx_pct = ovx.rolling(252, min_periods=200).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
ovx_p = asof_before(ovx_pct, entries)

# dollar momentum
dxy = rd("DXY_1d.csv")
dxy4 = asof_before(dxy / dxy.shift(20) - 1, entries)
dxy12 = asof_before(dxy / dxy.shift(60) - 1, entries)

# 3-2-1 crack spread in $/bbl
px = pd.concat([rd("CLF_1d.csv"), rd("RBF_1d.csv"), rd("HOF_1d.csv")], axis=1, keys=["cl", "rb", "ho"]).dropna()
px = px[~((px.index >= "2020-04-10") & (px.index <= "2020-05-20"))]   # negative WTI prices
crack = (2 * px.rb * 42 + px.ho * 42 - 3 * px.cl) / 3
crack_z = asof_before((crack - crack.rolling(252, min_periods=200).mean()) / crack.rolling(252, min_periods=200).std(), entries)
crack_m4 = asof_before(crack - crack.shift(20), entries)

# carry from the EIA curve (ends April 2024)
eia = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
carry = asof_before(np.sign(eia.RCLC1 - eia.RCLC2), entries)

# momentum of the tradable series itself
mom12 = asof_before(np.sign(uso_close / uso_close.shift(60) - 1), entries)
mom52 = asof_before(np.sign(uso_close / uso_close.shift(250) - 1), entries)

# realized volatility for position sizing
rv20 = asof_before(uso_close.pct_change().rolling(20).std() * np.sqrt(252), entries)


def tern(x, lo, hi):
    """+1 below lo, -1 above hi (contrarian) -> returned as array with NaN kept."""
    out = np.where(x < lo, 1.0, np.where(x > hi, -1.0, 0.0))
    out[np.isnan(x)] = np.nan
    return out


def keepnan(x, v):
    v = np.asarray(v, float)
    v[np.isnan(np.asarray(x, float))] = np.nan
    return v


S = pd.DataFrame(index=entries)
S["COT_contrarian_extreme"] = tern(cot_z.values, -1.5, 1.5)
S["COT_contrarian_linear"] = keepnan(cot_z, -np.clip(cot_z.values / 2, -1, 1))
S["COT_follow_flows_4w"] = keepnan(cot_d4, np.sign(cot_d4.values))
S["OVX_buy_fear"] = keepnan(ovx_p, (ovx_p.values > 0.9) * 1.0)
S["OVX_symmetric"] = keepnan(ovx_p, np.where(ovx_p.values > 0.9, 1.0, np.where(ovx_p.values < 0.1, -1.0, 0.0)))
S["DXY_against_dollar_4w"] = keepnan(dxy4, -np.sign(dxy4.values))
S["DXY_against_dollar_12w"] = keepnan(dxy12, -np.sign(dxy12.values))
S["CRACK_level"] = keepnan(crack_z, np.where(crack_z.values > 1, 1.0, np.where(crack_z.values < -1, -1.0, 0.0)))
S["CRACK_momentum_4w"] = keepnan(crack_m4, np.sign(crack_m4.values))
S["CARRY_long_short"] = carry.values
S["CARRY_long_only"] = keepnan(carry, (carry.values > 0) * 1.0)
S["MOM_12w"] = mom12.values
S["MOM_52w"] = mom52.values
NAMES = list(S.columns)
R = ret.values
OOS = entries >= CUT
IS = ~OOS


def strat(pos, r=R):
    p = np.nan_to_num(np.asarray(pos, float))
    dp = np.abs(np.diff(np.concatenate([[0.0], p])))
    return p * r - dp * HALF_SPREAD - (p != 0) * SWAP_WEEK


def tstat(x):
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 10 and x.std() > 0 else 0.0


def summarize(sr, mask, pos):
    x = sr[mask]
    p = np.nan_to_num(np.asarray(pos, float))[mask]
    eq = np.cumprod(1 + x)
    mu, sd = x.mean(), x.std(ddof=1)
    return dict(weeks=int(len(x)), in_market=round(float((p != 0).mean()), 2),
                ann_return=round(float(mu * 52), 4), ann_vol=round(float(sd * np.sqrt(52)), 4),
                sharpe=round(float(mu / sd * np.sqrt(52)), 2) if sd > 0 else 0.0,
                t=round(tstat(x), 2), maxdd=round(float((eq / np.maximum.accumulate(eq) - 1).min()), 3),
                hit=round(float((x[p != 0] > 0).mean()), 3) if (p != 0).any() else None)


def defined(pos):
    return np.isfinite(np.asarray(pos, float))


def combo(Sx, is_mask, rr=R):
    """Pre-registered rule: keep signals whose IS t >= 1.0, average their positions."""
    keep = [n for n in NAMES if tstat(strat(Sx[n], rr)[is_mask & defined(Sx[n])]) >= 1.0]
    if not keep:
        return keep, np.zeros(len(rr))
    pos = np.nanmean(np.vstack([Sx[n].values for n in keep]), axis=0)
    return keep, np.nan_to_num(pos)


def voltarget(pos, target=0.25, cap=2.0):
    sc = np.clip(target / rv20.values, 0, cap)
    return np.nan_to_num(pos * np.nan_to_num(sc, nan=0.0))


# ---------------------------------------------------------------- per-signal results
rows = []
oos_t = {}
for n in NAMES:
    sr = strat(S[n])
    d = defined(S[n])
    a, b = summarize(sr, IS & d, S[n]), summarize(sr, OOS & d, S[n])
    oos_t[n] = b["t"]
    rows.append(dict(signal=n, **{f"IS_{k}": v for k, v in a.items()}, **{f"OOS_{k}": v for k, v in b.items()}))
table = pd.DataFrame(rows)

# ---------------------------------------------------------------- null worlds (circular shifts)
max_null, combo_null = [], []
n_w = len(entries)
keep_real, pos_real = combo(S, IS)
real_combo_oos = summarize(strat(pos_real), OOS, pos_real)
for k in range(N_NULL):
    off = int(rng.integers(104, n_w - 104))
    Sx = pd.DataFrame({n: np.roll(S[n].values, off) for n in NAMES}, index=entries)
    ts = [tstat(strat(Sx[n])[OOS & defined(Sx[n])]) for n in NAMES]
    max_null.append(max(ts))
    kept, pc = combo(Sx, IS)
    combo_null.append(tstat(strat(pc)[OOS]) if kept else np.nan)   # NaN: the rule picked nothing
max_null, combo_null = np.array(max_null), np.array(combo_null)
table["OOS_p_family"] = [round(float((max_null >= oos_t[n]).mean()), 3) for n in NAMES]
table.to_csv(os.path.join(OUT, "new_edges_signals.csv"), index=False)

# ---------------------------------------------------------------- final combination
all_pos = np.nan_to_num(np.nanmean(S[NAMES].values, axis=1))
vt = voltarget(pos_real, 0.25)
res = dict(
    design=dict(costs=dict(half_spread=HALF_SPREAD, swap_per_week=SWAP_WEEK), split=str(CUT.date()),
                weeks_total=int(n_w), first=str(entries[0].date()), last=str(entries[-1].date())),
    combo_rule="keep signals with IS t >= 1.0, average positions",
    combo_selected=keep_real,
    combo_IS=summarize(strat(pos_real), IS, pos_real),
    combo_OOS=real_combo_oos,
    combo_OOS_ex2020=summarize(strat(pos_real), OOS & ~((entries >= "2020-03-01") & (entries <= "2020-06-30")), pos_real),
    combo_OOS_p_null=round(float((combo_null[np.isfinite(combo_null)] >= real_combo_oos["t"]).mean()), 3),
    combo_null_share_with_a_selection=round(float(np.isfinite(combo_null).mean()), 3),
    combo_voltarget25_IS=summarize(strat(vt), IS, vt),
    combo_voltarget25_OOS=summarize(strat(vt), OOS, vt),
    all_signals_average_OOS=summarize(strat(all_pos), OOS, all_pos),
    null_max_t_quantiles=dict(p50=round(float(np.quantile(max_null, .5)), 2), p95=round(float(np.quantile(max_null, .95)), 2)),
)
np.save(os.path.join(OUT, "new_edges_combo_weekly.npy"), np.vstack([entries.values.astype("datetime64[D]").astype(float), strat(vt)]))
json.dump(res, open(os.path.join(OUT, "new_edges.json"), "w"), indent=2)

pd.set_option("display.width", 250)
cols = ["signal", "IS_weeks", "IS_sharpe", "IS_t", "OOS_weeks", "OOS_in_market", "OOS_ann_return", "OOS_sharpe", "OOS_t", "OOS_maxdd", "OOS_p_family"]
print(table[cols].to_string(index=False))
print(json.dumps(res, indent=2))
