"""Daily-bar oil strategies. Each returns a list[Trade]."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import Costs, Trade, atr, ema, rsi, nights_between

# WTI printed negative prices in April 2020; most retail CFDs did not follow
# the expiring contract. We stand aside for that window on WTI only.
WTI_BLACKOUT = [("2020-04-01", "2020-05-31")]


def _in_blackout(ts, blackout):
    for a, b in blackout or []:
        if pd.Timestamp(a) <= ts <= pd.Timestamp(b) + pd.Timedelta(days=1):
            return True
    return False


class _Book:
    """Small helper that tracks one open position and records trades."""

    def __init__(self, costs: Costs):
        self.c = costs
        self.pos = None
        self.trades: list[Trade] = []

    def open(self, ts, direction, price, stop, reason):
        risk = abs(price - stop)
        if not np.isfinite(risk) or risk <= 0:
            return False
        self.pos = dict(t=ts, d=direction, px=price, stop0=stop, stop=stop,
                        risk=risk, reason=reason, pt=[], pp=[], bars=0)
        return True

    def mark(self, ts, close):
        self.pos["pt"].append(ts)
        self.pos["pp"].append(close)
        self.pos["bars"] += 1

    def close(self, ts, price):
        p = self.pos
        cost = self.c.spread + self.c.swap_per_night * nights_between(p["t"], ts)
        self.trades.append(Trade(p["t"], ts, p["d"], p["px"], price, p["risk"], cost,
                                 p["reason"], p["pt"], p["pp"]))
        self.pos = None


def donchian(df, N=55, M=20, k=2.0, costs=Costs(), blackout=None,
             trend_ma: int | None = None, longs=True, shorts=True):
    """Turtle-style breakout with stop orders. Levels come from bars <= t-1."""
    hiN = df.High.rolling(N).max().shift(1).values
    loN = df.Low.rolling(N).min().shift(1).values
    hiM = df.High.rolling(M).max().shift(1).values
    loM = df.Low.rolling(M).min().shift(1).values
    a = atr(df, 20).shift(1).values
    ma = df.Close.rolling(trend_ma).mean().shift(1).values if trend_ma else None
    prevC = df.Close.shift(1).values
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    idx = df.index
    s = costs.slip_stop
    bk = _Book(costs)
    for i in range(len(df)):
        ts = idx[i]
        if not np.isfinite(a[i]) or not np.isfinite(hiN[i]):
            continue
        black = _in_blackout(ts, blackout)
        if bk.pos is not None:
            p = bk.pos
            if black:
                bk.close(ts, O[i]); continue
            if p["d"] == 1:
                stop = max(p["stop0"], loM[i])
                if L[i] <= stop:
                    bk.close(ts, min(O[i], stop) - s); continue
            else:
                stop = min(p["stop0"], hiM[i])
                if H[i] >= stop:
                    bk.close(ts, max(O[i], stop) + s); continue
            bk.mark(ts, C[i]); continue
        if black:
            continue
        up_ok = longs and (ma is None or prevC[i] > ma[i])
        dn_ok = shorts and (ma is None or prevC[i] < ma[i])
        hit_up = up_ok and H[i] >= hiN[i]
        hit_dn = dn_ok and L[i] <= loN[i]
        if hit_up and hit_dn:
            continue  # ambiguous whipsaw day: stand aside
        if hit_up:
            px = max(O[i], hiN[i]) + s
            stop = px - k * a[i]
            if bk.open(ts, 1, px, stop, f"DON{N}/{M}"):
                if L[i] <= stop:            # worst case: stopped same bar
                    bk.close(ts, stop - s)
                else:
                    bk.mark(ts, C[i])
        elif hit_dn:
            px = min(O[i], loN[i]) - s
            stop = px + k * a[i]
            if bk.open(ts, -1, px, stop, f"DON{N}/{M}"):
                if H[i] >= stop:
                    bk.close(ts, stop + s)
                else:
                    bk.mark(ts, C[i])
    return bk.trades


def ema_cross(df, fast=20, slow=100, k=3.0, costs=Costs(), blackout=None):
    """Stop-and-reverse on EMA cross (decided at close, executed next open),
    with a protective k*ATR stop. After a stop-out we wait for a new cross."""
    f, sl = ema(df.Close, fast), ema(df.Close, slow)
    sig = np.sign(f - sl).shift(1).values          # known at the open of bar t
    a = atr(df, 20).shift(1).values
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    idx = df.index
    s = costs.slip_stop
    bk = _Book(costs)
    blocked_dir = 0
    for i in range(len(df)):
        ts = idx[i]
        if not (np.isfinite(sig[i]) and np.isfinite(a[i])) or sig[i] == 0:
            continue
        d = int(sig[i])
        black = _in_blackout(ts, blackout)
        if bk.pos is not None:
            p = bk.pos
            if black or d != p["d"]:
                bk.close(ts, O[i])
                blocked_dir = 0
            else:
                if p["d"] == 1 and L[i] <= p["stop"]:
                    bk.close(ts, min(O[i], p["stop"]) - s); blocked_dir = 1; continue
                if p["d"] == -1 and H[i] >= p["stop"]:
                    bk.close(ts, max(O[i], p["stop"]) + s); blocked_dir = -1; continue
                bk.mark(ts, C[i]); continue
        if black:
            continue
        if d == blocked_dir:
            continue
        blocked_dir = 0
        px = O[i]
        stop = px - d * k * a[i]
        if bk.open(ts, d, px, stop, f"EMA{fast}/{slow}"):
            if (d == 1 and L[i] <= stop) or (d == -1 and H[i] >= stop):
                bk.close(ts, stop - d * s); blocked_dir = d
            else:
                bk.mark(ts, C[i])
    return bk.trades


def tsmom(df, L=120, costs=Costs(), blackout=None, k_risk=2.0, stop_k: float | None = None):
    """Time-series momentum: monthly, position = sign(past L-day change).
    Risk unit for R = k_risk*ATR at entry (no stop unless stop_k given)."""
    C_ = df.Close
    mom = (C_ - C_.shift(L)).shift(1).values
    a = atr(df, 20).shift(1).values
    O, H, L_, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    idx = df.index
    month = idx.to_period("M")
    s = costs.slip_stop
    bk = _Book(costs)
    for i in range(1, len(df)):
        ts = idx[i]
        if not (np.isfinite(mom[i]) and np.isfinite(a[i])):
            continue
        black = _in_blackout(ts, blackout)
        new_month = month[i] != month[i - 1]
        if bk.pos is not None:
            p = bk.pos
            if black:
                bk.close(ts, O[i]); continue
            if stop_k is not None:
                if p["d"] == 1 and L_[i] <= p["stop"]:
                    bk.close(ts, min(O[i], p["stop"]) - s); continue
                if p["d"] == -1 and H[i] >= p["stop"]:
                    bk.close(ts, max(O[i], p["stop"]) + s); continue
            if new_month and np.sign(mom[i]) != p["d"]:
                bk.close(ts, O[i])
            else:
                bk.mark(ts, C[i]); continue
        if black or not new_month or mom[i] == 0:
            continue
        d = int(np.sign(mom[i]))
        px = O[i]
        if stop_k is not None:
            stop = px - d * stop_k * a[i]
        else:
            stop = px - d * k_risk * a[i]     # notional only
        if bk.open(ts, d, px, stop, f"TSMOM{L}"):
            if stop_k is None:
                bk.pos["stop"] = -np.inf if d == 1 else np.inf
            bk.mark(ts, C[i])
    return bk.trades


def rsi2_mr(df, lo=10, k=3.0, costs=Costs(), blackout=None, max_days=10, ma=200):
    """Connors-style short-term mean reversion in the direction of the 200-day trend."""
    r = rsi(df.Close, 2).values
    trend = df.Close.rolling(ma).mean().values
    sma5 = df.Close.rolling(5).mean().values
    a = atr(df, 20).values
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    idx = df.index
    s = costs.slip_stop
    bk = _Book(costs)
    pending = 0      # signal from yesterday's close, executed at today's open
    exit_next = False
    for i in range(len(df)):
        ts = idx[i]
        black = _in_blackout(ts, blackout)
        if bk.pos is not None:
            p = bk.pos
            if black or exit_next:
                bk.close(ts, O[i]); exit_next = False
            else:
                if p["d"] == 1 and L[i] <= p["stop"]:
                    bk.close(ts, min(O[i], p["stop"]) - s)
                elif p["d"] == -1 and H[i] >= p["stop"]:
                    bk.close(ts, max(O[i], p["stop"]) + s)
                else:
                    bk.mark(ts, C[i])
                    if (p["d"] == 1 and C[i] > sma5[i]) or (p["d"] == -1 and C[i] < sma5[i]) \
                            or p["bars"] >= max_days:
                        exit_next = True
        elif pending and not black and np.isfinite(a[i - 1]):
            px = O[i]
            stop = px - pending * k * a[i - 1]
            if bk.open(ts, pending, px, stop, f"RSI2<{lo}"):
                if (pending == 1 and L[i] <= stop) or (pending == -1 and H[i] >= stop):
                    bk.close(ts, stop - pending * s)
                else:
                    bk.mark(ts, C[i])
                    if (pending == 1 and C[i] > sma5[i]) or (pending == -1 and C[i] < sma5[i]):
                        exit_next = True
        pending = 0
        if bk.pos is None and np.isfinite(r[i]) and np.isfinite(trend[i]):
            if r[i] < lo and C[i] > trend[i]:
                pending = 1
            elif r[i] > 100 - lo and C[i] < trend[i]:
                pending = -1
    return bk.trades
