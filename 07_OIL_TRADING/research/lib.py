"""
Oil strategy research engine (WTI / Brent).

Everything is measured in price points ($ per barrel), not percent,
because a CFD's P&L is (exit - entry) * barrels. This also survives the
negative WTI print of April 2020.

No look-ahead:
  * every indicator used to decide on bar t is computed from bars <= t-1,
    or from bar t's close with execution at bar t+1's open.
  * stop orders fill at the worse of (level, open) when price gaps through.
  * if the entry/stop/target order inside one bar is ambiguous we assume
    the WORST case (stop first).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Cost model (retail CFD on USOIL / UKOIL, per barrel)
# --------------------------------------------------------------------------
@dataclass
class Costs:
    spread: float = 0.05      # paid once per round trip ($/bbl)
    slip_stop: float = 0.02   # extra slippage on each stop-order fill
    swap_per_night: float = 0.01  # holding cost per night, both directions

    def scaled(self, k: float) -> "Costs":
        return Costs(self.spread * k, self.slip_stop * k, self.swap_per_night * k)


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int            # +1 long, -1 short
    entry: float
    exit: float
    risk: float               # $/bbl between entry and initial stop
    cost: float               # total $/bbl costs (spread+slippage+swap)
    reason: str = ""
    # mark-to-market path (closing prices while open) for equity curves
    path_times: list = field(default_factory=list)
    path_prices: list = field(default_factory=list)

    @property
    def pnl(self) -> float:   # $/bbl after costs
        return self.direction * (self.exit - self.entry) - self.cost

    @property
    def R(self) -> float:
        return self.pnl / self.risk


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load(path: str, tz: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    idx = pd.to_datetime(df.index, utc=(tz is not None))
    if tz is not None:
        idx = idx.tz_convert(tz)
    df.index = idx
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna()
    df = df[(df.High >= df.Low) & (df.High >= df.Open) & (df.High >= df.Close)
            & (df.Low <= df.Open) & (df.Low <= df.Close)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()  # Wilder


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def nights_between(t0: pd.Timestamp, t1: pd.Timestamp) -> int:
    """Calendar nights a position is held (swap is charged per night)."""
    return max(0, (t1.normalize() - t0.normalize()).days)


# --------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------
def trade_stats(trades: list[Trade]) -> dict:
    if not trades:
        return dict(n=0)
    R = np.array([t.R for t in trades])
    wins, losses = R[R > 0], R[R <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf
    # trade-level equity at 1% risk (compounded) for a quick drawdown read
    eq = np.cumprod(1 + 0.01 * R)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    # t-stat of mean R (is the edge distinguishable from zero?)
    t = R.mean() / (R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 2 and R.std() > 0 else np.nan
    kelly = R.mean() / R.var() if R.var() > 0 else np.nan
    return dict(n=len(R), win=float((R > 0).mean()), avgR=float(R.mean()),
                medR=float(np.median(R)), pf=float(pf), tstat=float(t),
                maxdd_1pct=float(dd), kelly=float(kelly),
                bestR=float(R.max()), worstR=float(R.min()))


def split(trades: list[Trade], cut) -> tuple[list[Trade], list[Trade]]:
    cut = pd.Timestamp(cut)
    if trades and trades[0].entry_time.tzinfo is not None and cut.tzinfo is None:
        cut = cut.tz_localize(trades[0].entry_time.tzinfo)
    a = [t for t in trades if t.entry_time < cut]
    b = [t for t in trades if t.entry_time >= cut]
    return a, b


def equity_curve(trades: list[Trade], risk_frac: float, start: float = 1.0,
                 index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Mark-to-market equity, sizing each trade from equity at entry.

    Supports overlapping trades (portfolios). Units = risk_frac*E/risk.
    """
    if not trades:
        return pd.Series(dtype=float)
    if index is None:
        times = sorted({t for tr in trades for t in tr.path_times} |
                       {tr.entry_time for tr in trades} | {tr.exit_time for tr in trades})
        index = pd.DatetimeIndex(times)
    # events per timestamp
    eq = start
    out = []
    open_pos = []   # [trade, units, last_price]
    by_entry = {}
    for tr in sorted(trades, key=lambda x: x.entry_time):
        by_entry.setdefault(tr.entry_time, []).append(tr)
    path_lookup = {}
    for tr in trades:
        path_lookup[id(tr)] = dict(zip(tr.path_times, tr.path_prices))
    for ts in index:
        # mark open positions
        still = []
        for pos in open_pos:
            tr, units, last = pos
            if ts >= tr.exit_time:
                eq += units * tr.direction * (tr.exit - last)
                eq -= units * tr.cost            # all costs booked at exit
            else:
                px = path_lookup[id(tr)].get(ts)
                if px is not None:
                    eq += units * tr.direction * (px - last)
                    pos[2] = px
                still.append(pos)
        open_pos = still
        for tr in by_entry.get(ts, []):
            units = risk_frac * max(eq, 0) / tr.risk
            if ts >= tr.exit_time:   # opened and closed in same bar
                eq += units * (tr.direction * (tr.exit - tr.entry) - tr.cost)
            else:
                px = path_lookup[id(tr)].get(ts, tr.entry)
                eq += units * tr.direction * (px - tr.entry)
                open_pos.append([tr, units, px])
        out.append(eq)
    return pd.Series(out, index=index)


def curve_stats(eq: pd.Series, periods_per_year: float) -> dict:
    eq = eq[eq > 0]
    if len(eq) < 3:
        return {}
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    sharpe = r.mean() / r.std() * np.sqrt(periods_per_year) if r.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=float(cagr), sharpe=float(sharpe), maxdd=float(dd), years=float(years))
