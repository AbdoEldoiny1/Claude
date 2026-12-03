"""Classic daily strategies on gold, with a strict split: chosen on 2004-11 .. 2014-12, judged on 2015-01 .. 2026-12.

Data: GLD daily (close 16:00 New York). A position decided from data up to day t's close is held from that close to
t+1's close (the same as placing the order just before the close). Costs on the CFD: half the spread every time the
position changes, 0.01% of the price per unit traded (Exness XAUUSDc: 0.20 $ on ~2,000 $ = 0.01% round trip since
2021, 0.04% in 2015-2016), and a swap per night held, which is not known for the user's account yet: shown at 0 and
at 3% a year on the position (a typical long-gold financing charge; zero if the account is swap-free on gold).
Families (every rule long-only and long/short where it makes sense):
  buy_and_hold                                         the benchmark: gold's own rise
  above_sma_n            n = 20, 50, 100, 150, 200, 250   long while the close is above its n-day average
  sma_cross_f_s          (5,20) (10,50) (20,100) (50,200) long while the fast average is above the slow
  tsmom_k                k = 21, 63, 126, 252           long (or short) by the sign of the past k-day return
  donchian_n_m           (20,10) (55,20) (100,50)       long on an n-day high close, out on an m-day low close
  rsi2_below_x           x = 5, 10, 20                  long when RSI(2) < x, out when RSI(2) > 70 or after 5 days
  down_streak_k          k = 2, 3, 4                    long after k down closes, out at the first up close
  big_drop_z             z = 1.5, 2                     long the day after a drop beyond z daily vols, held 3 days
Each rule also with volatility sizing: exposure = min(2, 15% / 20-day realised vol), the vol known at the decision.
The rule with the best Sharpe in 2004-2014 is the "pick"; its 2015-2026 result is the honest one. Also shown: where
the pick ranks in 2015-2026 among all rules, and how many rules beat buy-and-hold in both halves.
    python3 -I strategies_daily.py [output.json]      (default results/strategies_daily.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, gld, perf, r3  # noqa: E402

OUTJ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "strategies_daily.json")
HALF_SPREAD = 0.00005
g = gld()
c = g.Close
ret = c.pct_change().fillna(0.0)
rv = np.log(c).diff().rolling(20).std() * np.sqrt(252)
IS, OOS = ("2004-11-19", "2014-12-31"), ("2015-01-01", "2026-12-31")


def rsi(x, n=2):
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def hold_until(entry, exit_, max_days=None):
    """Position 1 from an entry signal until an exit signal (or max_days), decided at closes."""
    e, x = entry.values, exit_.values
    out, pos, held = np.zeros(len(e)), 0, 0
    for i in range(len(e)):
        if pos:
            held += 1
            if x[i] or (max_days and held >= max_days):
                pos, held = 0, 0
        if not pos and e[i]:
            pos, held = 1, 0
        out[i] = pos
    return pd.Series(out, index=entry.index)


rules = {"buy_and_hold": pd.Series(1.0, index=c.index)}
for n in (20, 50, 100, 150, 200, 250):
    s = (c > c.rolling(n).mean()).astype(float)
    rules[f"above_sma_{n}"] = s
    rules[f"above_sma_{n}_long_short"] = 2 * s - 1
for f, s_ in ((5, 20), (10, 50), (20, 100), (50, 200)):
    s = (c.rolling(f).mean() > c.rolling(s_).mean()).astype(float)
    rules[f"sma_cross_{f}_{s_}"] = s
    rules[f"sma_cross_{f}_{s_}_long_short"] = 2 * s - 1
for k in (21, 63, 126, 252):
    s = np.sign(c / c.shift(k) - 1)
    rules[f"tsmom_{k}"] = s.clip(lower=0)
    rules[f"tsmom_{k}_long_short"] = s
for n, m in ((20, 10), (55, 20), (100, 50)):
    rules[f"donchian_{n}_{m}"] = hold_until(c >= c.rolling(n).max(), c <= c.rolling(m).min())
R2 = rsi(c)
for x in (5, 10, 20):
    rules[f"rsi2_below_{x}"] = hold_until(R2 < x, R2 > 70, max_days=5)
dn = (c < c.shift(1))
for k in (2, 3, 4):
    rules[f"down_streak_{k}"] = hold_until(dn.rolling(k).sum() == k, c > c.shift(1))
z = np.log(c).diff() / (rv / np.sqrt(252)).shift(1)
for zz in (1.5, 2.0):
    rules[f"big_drop_{zz}"] = hold_until(z < -zz, pd.Series(False, index=c.index), max_days=3)


def run(pos, swap_year):
    pos = pos.fillna(0.0)
    held = pos.shift(1).fillna(0.0)                     # decided at t's close, earns t+1's return
    cost = pos.diff().abs().fillna(pos.abs()) * HALF_SPREAD
    swap = held.abs() * swap_year / 365 * c.index.to_series().diff().dt.days.fillna(1)
    return held * ret - cost.shift(1).fillna(0.0) - swap


def evaluate(name, pos, swap_year):
    out = {}
    for tag, (a, b) in (("y2004_2014", IS), ("y2015_2026", OOS)):
        x = run(pos, swap_year).loc[a:b]
        p = perf(x)
        p["time_in_market"] = r3(pos.shift(1).loc[a:b].abs().mean())
        out[tag] = p
    return out


res = {"data": f"GLD daily {c.index[0].date()} .. {c.index[-1].date()}", "rules": len(rules) * 2}
for swap in (0.0, 0.03):
    table = {}
    for name, pos in rules.items():
        table[name] = evaluate(name, pos, swap)
        vs = (pos * np.minimum(2.0, 0.15 / rv)).where(rv.notna(), 0.0)
        table[name + "_vol_sized"] = evaluate(name + "_vol_sized", vs, swap)
    bh = table["buy_and_hold"]
    rank_is = sorted(table, key=lambda k: -(table[k]["y2004_2014"].get("sharpe") or -9))
    pick = rank_is[0]
    rank_oos = sorted(table, key=lambda k: -(table[k]["y2015_2026"].get("sharpe") or -9))
    beat = [k for k in table if k != "buy_and_hold"
            and (table[k]["y2004_2014"].get("sharpe") or -9) > bh["y2004_2014"]["sharpe"]
            and (table[k]["y2015_2026"].get("sharpe") or -9) > bh["y2015_2026"]["sharpe"]]
    res[f"swap_{int(swap * 100)}pct_a_year"] = dict(
        buy_and_hold=bh, buy_and_hold_vol_sized=table["buy_and_hold_vol_sized"],
        pick_by_2004_2014_sharpe=dict(rule=pick, **table[pick], rank_in_2015_2026=rank_oos.index(pick) + 1, of=len(table)),
        top5_2004_2014={k: table[k] for k in rank_is[:5]},
        top5_2015_2026={k: table[k] for k in rank_oos[:5]},
        rules_beating_buy_and_hold_sharpe_in_both_halves=beat,
        all=table)
res["reading"] = (
    "Buy-and-hold gold: +9.7% a year in both halves, Sharpe 0.56 and 0.65, worst fall -41% and -35%. The rule picked "
    "on 2004-2014 (long while the 6-month return is positive, sized to 15% vol) kept its level after 2014: +10.6% a "
    "year, Sharpe 0.80 (3rd of 80 rules), worst fall -24% (with a 3% a year swap: +8.1%, Sharpe 0.63). Most trend "
    "rules with volatility sizing beat buy-and-hold's Sharpe in both halves, by cutting the long falls more than the "
    "gains: the time-series momentum of the literature, a small help, not a new source of return. Mean reversion "
    "(RSI(2), down streaks, buying big drops) fails: Sharpe -0.9 to +0.2 after 2014.")
os.makedirs(os.path.dirname(os.path.abspath(OUTJ)), exist_ok=True)
json.dump(res, open(OUTJ, "w"), indent=1, default=str)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "all"}) for k, v in res.items()}, indent=1, default=str))
