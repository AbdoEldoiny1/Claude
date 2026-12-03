"""The gold plan on a 31$ cent account, priced on Exness's own XAUUSDc quotes (2015-08 .. 2026-11).

Account assumption (to be checked in MT5 -> XAUUSDc -> Specification): 1 lot = 1 ounce on the cent account (100 oz
on a standard account), smallest order 0.01 lot = 0.01 oz, so one step is 0.01 oz: about 38$ of gold at 3,800$
(1.2 times a 31$ account). Positions are whole steps; a size that rounds to zero steps is not traded.
Parts:
  yearend   the holiday trade on Christmas and New Year only: the part that holds against normal days near it in
            every sample (holiday_placebo_gold.py)
  holiday   on each CME/NYSE holiday (holiday_timing_gold.py): buy at the ask at 16:00 New York (23:00 Cairo) on the
            session before the pre-holiday session, sell at the bid at 03:00 New York (10:00 Cairo) on the session
            after the holiday. Size: exposure = min(cap, target / realised vol), target and cap per risk level.
  trend     long while GLD is above its level 126 sessions back (strategies_daily.py's pick, known at the previous
            GLD close), resized every day at 15:59 New York; exposure = min(cap, target / realised vol).
Costs: the real spread (in at the ask, out at the bid; the trend pays half the spread on each step it adds or cuts)
and a swap per calendar day held: 0 (swap-free) or 3% or 6% a year on the position (long gold usually pays).
Realised vol: 20 daily 15:59 marks, known before the decision.
Reported: final equity from 31$ started in 2016-02 (the first month the trend rule can read), 2019-01, 2021-01,
2024-01 and 2025-01; worst fall; trades; and every 12-month stretch started at a month's beginning (how often the
account is up after a year, the median and the worst).
    python3 -I plan_gold.py [output.json]      (default results/plan_gold.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calendars import nymex_holidays  # noqa: E402
from common import OUT, gld, r3  # noqa: E402
from sessions import at, minutes, session_days  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "plan_gold.json")
EQUITY, STEP_OZ = 31.0, 0.01
LEVELS = {"low": (0.25, 3.0), "medium": (0.5, 3.0), "high": (1.0, 6.0)}
TREND_LEVELS = {"low": (0.15, 1.5), "medium": (0.25, 2.5), "high": (0.5, 4.0)}
m, T = minutes()
BO, AO = m.bo.values, m.ao.values
S = session_days()

# daily marks at 15:59 New York
marks = {}
for d in S:
    j = at(d + pd.Timedelta(hours=15, minutes=59))
    if j >= 0:
        marks[d] = (BO[j], AO[j])
X = pd.DataFrame(marks, index=["bid", "ask"]).T
X["mid"] = (X.bid + X.ask) / 2
ret = X.mid.pct_change()
rv = (np.log(X.mid).diff().rolling(20).std() * np.sqrt(252)).shift(1)
g = gld().Close
trend_gld = (g / g.shift(126) - 1 > 0).astype(float).where(g.shift(126).notna())
trend = trend_gld.reindex(X.index.union(trend_gld.index)).ffill().reindex(X.index).shift(1)   # GLD close before

# holiday events: P0 = the session before the pre-holiday one, Q = the session after the holiday
hol = nymex_holidays("2015-08-01", "2026-12-31")
YEAR_END = {"Christmas", "NewYear"}
EV = []
for h, hname in hol.items():
    before, after = S[S < h], S[S > h]
    if len(before) >= 2 and len(after) and (h - before[-1]).days <= 4 and (after[0] - h).days <= 4:
        p0, q = before[-2], after[0]
        ja, jb = at(p0 + pd.Timedelta(hours=16)), at(q + pd.Timedelta(hours=3))
        if ja >= 0 and jb >= 0:
            EV.append(dict(entry_day=p0, exit_day=q, ask=AO[ja], bid=BO[jb], holiday=hname,
                           days=(q + pd.Timedelta(hours=3) - p0 - pd.Timedelta(hours=16)).total_seconds() / 86400))
EV = pd.DataFrame(EV)


def run(start, parts, level, swap_year, end=None):
    """Equity path from 31$ at `start`: parts = {"holiday" (every holiday) or "yearend" (Christmas and New Year
    only, holiday_placebo_gold.py), "trend"}."""
    xs = X.loc[start:end]
    eq, oz, peak, mdd = EQUITY, 0.0, EQUITY, 0.0
    path, trades = {}, []
    ev = EV[(EV.entry_day >= xs.index[0]) & (EV.exit_day <= xs.index[-1])]
    if "yearend" in parts:
        ev = ev[ev["holiday"].isin(YEAR_END)]
    ev = ev.set_index("exit_day")
    hol_on = "holiday" in parts or "yearend" in parts
    tgt_h, cap_h = LEVELS[level]
    tgt_t, cap_t = TREND_LEVELS[level]
    prev_mid = None
    for d, row in xs.iterrows():
        if prev_mid is not None and oz:
            eq += oz * (row.mid - prev_mid) - oz * prev_mid * swap_year / 365 * max(1, (d - prev_d).days)
        if hol_on and d in ev.index:
            e = ev.loc[[d]].iloc[0]
            v = rv.get(e.entry_day, np.nan)
            eq_in = path.get(e.entry_day, eq)                   # sized on the equity at the entry
            if np.isfinite(v) and v > 0 and eq_in > 0:
                expo = min(cap_h, tgt_h / v)
                steps = int(round(expo * eq_in / (STEP_OZ * e.ask)))
                if steps >= 1:
                    q = steps * STEP_OZ
                    pnl = q * (e.bid - e.ask) - q * e.ask * swap_year / 365 * e.days
                    eq += pnl
                    trades.append(dict(day=str(d.date()), oz=round(q, 2), pnl=round(pnl, 3), pct=round(pnl / (eq - pnl) * 100, 2)))
        if "trend" in parts:
            v, tr = rv.get(d, np.nan), trend.get(d, np.nan)
            want = 0.0
            if tr == 1.0 and np.isfinite(v) and v > 0 and eq > 0:
                want = STEP_OZ * int(round(min(cap_t, tgt_t / v) * eq / (STEP_OZ * row.mid)))
            if want != oz:
                eq -= abs(want - oz) * (row.ask - row.bid) / 2
                oz = want
        prev_mid, prev_d = row.mid, d
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
        path[d] = eq
        if eq <= 0:
            break
    return dict(final=r3(eq), max_drawdown_pct=r3(mdd * 100), holiday_trades=len(trades),
                holiday_winners=r3(np.mean([t["pnl"] > 0 for t in trades])) if trades else None,
                worst_holiday_trade_pct=min([t["pct"] for t in trades]) if trades else None), path, trades


res = {"data": f"Exness XAUUSDc 15:59 marks {X.index[0].date()} .. {X.index[-1].date()}, {len(EV)} holidays",
       "assumption": "1 lot = 1 oz on the cent account, 0.01 lot smallest: check in MT5",
       "price_now": r3(X.mid.iloc[-1]), "one_step_in_usd_now": r3(STEP_OZ * X.mid.iloc[-1])}
starts = ["2016-02-01", "2019-01-01", "2021-01-01", "2024-01-01", "2025-01-01"]
for swap in (0.0, 0.03, 0.06):
    block = {}
    for parts in (("holiday",), ("yearend",), ("trend",), ("holiday", "trend")):
        for level in LEVELS:
            key = "+".join(parts) + "_" + level
            block[key] = {s: run(s, parts, level, swap)[0] for s in starts}
    # buy and hold one step from each start
    bh = {}
    for s in starts:
        xs = X.loc[s:]
        q = STEP_OZ
        eq = EQUITY + q * (xs.mid - xs.ask.iloc[0]) - q * xs.mid * 0  # spread in, no swap here
        days = (xs.index - xs.index[0]).days
        eq = eq - q * xs.mid.iloc[0] * swap * days / 365
        bh[s] = dict(final=r3(eq.iloc[-1]), max_drawdown_pct=r3(((eq / eq.cummax()) - 1).min() * 100))
    block["buy_and_hold_one_step"] = bh
    res[f"swap_{int(swap * 100)}pct_a_year"] = block

# every 12-month stretch (no swap and 3%)
roll = {}
for swap in (0.0, 0.03):
    for parts in (("holiday",), ("yearend",), ("trend",), ("holiday", "trend")):
        for level in ("medium", "high"):
            finals = []
            for s in pd.date_range("2016-02-01", X.index[-1] - pd.DateOffset(months=12), freq="MS"):
                finals.append(run(s, parts, level, swap, end=s + pd.DateOffset(months=12))[0]["final"])
            f = np.array(finals, float)
            roll[f"{'+'.join(parts)}_{level}_swap{int(swap * 100)}"] = dict(
                stretches=int(len(f)), share_up=r3((f > EQUITY).mean()), median=r3(np.median(f)),
                p10=r3(np.percentile(f, 10)), worst=r3(f.min()), best=r3(f.max()))
res["every_12_months_from_31"] = roll
_, _, tr = run("2016-02-01", ("holiday",), "medium", 0.0)
res["holiday_trades_medium_no_swap"] = tr
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "holiday_trades_medium_no_swap"}, indent=1, default=str))
