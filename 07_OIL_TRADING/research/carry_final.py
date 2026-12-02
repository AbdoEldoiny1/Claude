"""The one effect that survived everything: carry, long only.

Rule: if the front WTI future is ABOVE the second one (backwardation) be long, otherwise flat.
P&L: USO daily (rolled WTI futures, the closest public proxy to an oil CFD), 2006-04 .. 2024-04
(the EIA curve that gives the signal stops in April 2024). Signal from yesterday's curve,
position from today's open... we use close-to-close with a one-day lag (no look-ahead).

Questions answered:
  1) does a protective stop help or hurt?
  2) does sizing by volatility help?
  3) for a $31 account: what happens in 3 and 12 months at each risk level?
Costs: half-spread 0.035% per unit of position change, swap 0.02% per trading day held.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
HALF_SPREAD, SWAP_DAY = 0.00035, 0.0002
CUT = pd.Timestamp("2016-01-01")
rng = np.random.default_rng(5)

uso = pd.read_csv(os.path.join(DATA, "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
eia = pd.read_csv(os.path.join(DATA, "eia/eia_curve_spot.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
ovx = pd.read_csv(os.path.join(DATA, "OVX_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index().Close

c = uso.Close
r = c.pct_change()
back = (eia.RCLC1 - eia.RCLC2).reindex(c.index).ffill(limit=5)
sig = (back > 0).astype(float).where(back.notna())
sig = sig.shift(1)                                   # decide on yesterday's curve
end = eia.RCLC1.dropna().index[-1]
df = pd.DataFrame({"r": r, "sig": sig, "ovx": ovx.reindex(c.index).ffill(limit=5).shift(1),
                   "rv": (r.rolling(20).std() * np.sqrt(252)).shift(1)}).loc["2006-05-01":end].dropna()
tr = (uso.High - uso.Low).reindex(df.index) / c.shift(1).reindex(df.index)
atr_pct = tr.rolling(20).mean().shift(1).bfill()


def run(sizing="none", target=0.25, stop_atr=None, cooldown=5):
    """Returns daily strategy returns. sizing: 'none' (1x), 'rv' (realized vol), 'ovx' (implied vol)."""
    pos_prev, out, entry_eq, eq, wait = 0.0, [], 1.0, 1.0, 0
    for i, (d, row) in enumerate(df.iterrows()):
        want = row.sig
        if sizing == "rv":
            want *= min(2.0, target / max(row.rv, 1e-6))
        elif sizing == "ovx":
            want *= min(2.0, target / max(row.ovx / 100, 1e-6))
        if wait > 0:
            want, wait = 0.0, wait - 1
        pos = want
        if pos_prev == 0 and pos != 0:
            entry_eq = eq
        ret = pos * row.r - abs(pos - pos_prev) * HALF_SPREAD - (pos != 0) * abs(pos) * SWAP_DAY
        eq *= 1 + ret
        out.append(ret)
        if stop_atr is not None and pos != 0:
            # protective stop: loss since entry larger than stop_atr x ATR (scaled by position)
            if eq / entry_eq - 1 < -stop_atr * atr_pct.iloc[i] * abs(pos):
                wait = cooldown
                pos = 0.0
        pos_prev = pos
    return pd.Series(out, index=df.index)


def stats(x):
    eq = (1 + x).cumprod()
    mu, sd = x.mean(), x.std()
    return dict(ann_return=round(float(mu * 252), 4), ann_vol=round(float(sd * np.sqrt(252)), 4),
                sharpe=round(float(mu / sd * np.sqrt(252)), 2), t=round(float(mu / sd * np.sqrt(len(x))), 2),
                maxdd=round(float((eq / eq.cummax() - 1).min()), 3), in_market=round(float((x != 0).mean()), 2))


variants = {
    "1x_no_stop": dict(),
    "1x_stop3ATR": dict(stop_atr=3),
    "1x_stop5ATR": dict(stop_atr=5),
    "vol_rv25_no_stop": dict(sizing="rv", target=0.25),
    "vol_ovx25_no_stop": dict(sizing="ovx", target=0.25),
    "vol_ovx25_stop5ATR": dict(sizing="ovx", target=0.25, stop_atr=5),
    "buy_and_hold_1x": None,
}
res, series = {}, {}
for name, kw in variants.items():
    x = (df.r - SWAP_DAY) if kw is None else run(**kw)
    series[name] = x
    res[name] = {"IS_2006_2015": stats(x[x.index < CUT]), "OOS_2016_2024": stats(x[x.index >= CUT])}

# ---- $31 account, risk levels expressed as annual volatility of the account
base = series["vol_ovx25_no_stop"]
oos = base[base.index >= CUT].values / 0.25            # returns per 100% target vol... rescale below
mc = []
for target in [0.25, 0.5, 1.0, 1.5]:
    daily = oos * target
    for horizon in [63, 252]:
        n_paths, block = 20000, 20
        ends, ruined = np.empty(n_paths), 0
        for p in range(n_paths):
            eq, t = 31.0, 0
            dead = False
            while t < horizon:
                s = rng.integers(0, len(daily) - block)
                for v in daily[s:s + block]:
                    eq *= 1 + v
                    t += 1
                    if eq < 31 * 0.2:
                        dead = True
                        break
                    if t >= horizon:
                        break
                if dead:
                    break
            ruined += dead
            ends[p] = 0.0 if dead else eq
        mc.append(dict(account_vol=target, days=horizon, median=round(float(np.median(ends)), 2),
                       p10=round(float(np.quantile(ends, .1)), 2), p90=round(float(np.quantile(ends, .9)), 2),
                       p_double=round(float((ends >= 62).mean()), 4), p_x10=round(float((ends >= 310).mean()), 5),
                       p_10k=round(float((ends >= 10000).mean()), 6), p_ruin=round(ruined / n_paths, 4)))
res["account_31usd_monte_carlo"] = mc
res["note"] = "signal ends 2024-04 (EIA curve); live signal comes from active contracts on Yahoo (signal_today.py)"
json.dump(res, open(os.path.join(OUT, "carry_final.json"), "w"), indent=2)
for k, v in res.items():
    if k != "account_31usd_monte_carlo" and isinstance(v, dict):
        print(f"{k:22s} IS {v['IS_2006_2015']}\n{'':22s} OOS {v['OOS_2016_2024']}")
print(pd.DataFrame(mc).to_string(index=False))
