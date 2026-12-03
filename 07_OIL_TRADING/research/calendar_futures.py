"""Phase A3: futures-calendar effects (index roll, contract expiry) and month-of-year seasonality.

P&L: rolled front WTI future (EIA, 1986-01 .. 2024-04, rolled on the exchange expiry calendar).
Each test is long or short the front contract on a set of days; the direction is chosen on 1986-2005 (IS)
and judged on 2006-2024 (OOS). Costs: 0.07% spread per entry+exit spread over the window, 0.02% swap per day.

  GSCI_ROLL_bd5_9      the 5th-9th trading days of the month, when commodity index funds roll (sell front, buy next)
  PRE_GSCI_bd1_4       the 4 days before that (front-running window)
  POST_GSCI_bd10_14    the 5 days after it
  EXPIRY_LAST3         the last 3 days of the front contract (a CFD has usually rolled by then: understanding only)
  NEW_FRONT_FIRST3     the first 3 days after the roll
  MONTH_JAN..DEC       whole calendar months (seasonality)

Family-wise null: returns are shifted in time against the fixed calendar (3,000 random offsets); the
direction is re-chosen on the shifted IS each time and the best OOS net t of all 17 tests is kept.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SPREAD, SWAP = 0.0007, 0.0002
CUT = pd.Timestamp("2006-01-01")
N_NULL = 3000
rng = np.random.default_rng(31)

src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fundamentals.py")
ns = {"__file__": src_path}
exec(compile(open(src_path, encoding="utf-8").read().split("# weekly entries")[0], src_path, "exec"), ns)
r = ns["r1"][ns["r1"].index <= ns["end_eia"]]
r = r[(r.index < "2020-03-15") | (r.index > "2020-06-15")]
r = r[~r.index.isin(nymex_holidays().index)].iloc[1:]
d = r.index
rd = pd.DatetimeIndex(sorted(x for x in ns["RD"] if x in d))          # first day of each new front contract

pos_in_month = pd.Series(1, index=d).groupby([d.year, d.month]).cumsum().values
roll_pos = d.get_indexer(rd)
nxt = np.searchsorted(roll_pos, np.arange(len(d)))                      # index of the next roll at/after each day
days_to_roll = np.where(nxt < len(roll_pos), roll_pos[np.minimum(nxt, len(roll_pos) - 1)] - np.arange(len(d)), 99)
prv = np.searchsorted(roll_pos, np.arange(len(d)), side="right") - 1
days_since_roll = np.where(prv >= 0, np.arange(len(d)) - roll_pos[np.maximum(prv, 0)], 99)

tests = {
    "GSCI_ROLL_bd5_9": (pos_in_month >= 5) & (pos_in_month <= 9),
    "PRE_GSCI_bd1_4": pos_in_month <= 4,
    "POST_GSCI_bd10_14": (pos_in_month >= 10) & (pos_in_month <= 14),
    "EXPIRY_LAST3": (days_to_roll >= 1) & (days_to_roll <= 3),
    "NEW_FRONT_FIRST3": days_since_roll <= 2,
}
for m, name in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1):
    tests[f"MONTH_{name}"] = np.asarray(d.month == m)
M = np.array([np.asarray(v, bool) for v in tests.values()])
IS, OOS = np.asarray(d < CUT), np.asarray(d >= CUT)


def run_len(mask):
    """average length of consecutive runs of True (how long one 'trade' lasts)"""
    m = np.r_[False, mask, False].astype(int)
    starts, ends = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
    return float(np.mean(ends - starts)) if len(starts) else 1.0


L = np.array([run_len(m) for m in M])
tstat = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(len(x))


def run(x):
    out = []
    for m, l in zip(M, L):
        a, b = x[m & IS], x[m & OOS]
        side = 1.0 if a.mean() > 0 else -1.0
        net = b * side - SWAP - SPREAD / l
        out.append((a.mean(), tstat(a), b.mean(), tstat(b), net.mean(), tstat(net), tstat(np.r_[a, b])))
    return np.array(out)


x = r.values
real = run(x)
T = pd.DataFrame(real, columns=["IS_mean", "IS_t", "OOS_mean", "OOS_t", "OOS_net_mean", "OOS_net_t", "ALL_t"],
                 index=list(tests))
for col in ("IS_mean", "OOS_mean", "OOS_net_mean"):
    T[col] = (T[col] * 100).round(3)                                    # % per day
T = T.round(2)
T.insert(0, "days_per_trade", L.round(1))
offs = rng.integers(260, len(x) - 260, N_NULL)
best_oos, best_all = np.empty(N_NULL), np.empty(N_NULL)
for k, o in enumerate(offs):
    z = run(np.roll(x, o))
    best_oos[k], best_all[k] = z[:, 5].max(), np.abs(z[:, 6]).max()
T["p_family_OOS_net"] = [round(float((best_oos >= v).mean()), 4) for v in real[:, 5]]
T["p_family_ALL"] = [round(float((best_all >= abs(v)).mean()), 4) for v in real[:, 6]]
T.to_csv(os.path.join(OUT, "calendar_futures.csv"))
json.dump(dict(period=f"{d[0].date()}..{d[-1].date()}", n_null=N_NULL,
               null_best_oos_net_t_95pct=round(float(np.quantile(best_oos, .95)), 2),
               null_best_all_abs_t_95pct=round(float(np.quantile(best_all, .95)), 2)),
          open(os.path.join(OUT, "calendar_futures_null.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(f"period {d[0].date()}..{d[-1].date()}, {len(rd)} rolls")
print(T.to_string())
print("null 95%: best OOS net t <", round(float(np.quantile(best_oos, .95)), 2),
      "| best full-sample |t| <", round(float(np.quantile(best_all, .95)), 2))
