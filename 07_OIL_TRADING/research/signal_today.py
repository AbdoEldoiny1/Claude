"""Today's signal for the final oil strategy (carry, long only, sized by volatility).

    python3 signal_today.py                 # $31 account, medium risk
    python3 signal_today.py --equity 45 --risk high

Rule (tested in carry_final.py):
  - front WTI future above the next one (backwardation)  -> be LONG
  - front below or equal to the next one (contango)      -> be FLAT (no position)
  - size: the account should swing about 50% a year (medium) or 100% (high);
    with oil's current volatility that gives the barrels below.
The front contract switches to the next one 5 business days before its last trading day,
roughly when CFD brokers roll.
"""
import argparse
import datetime as dt
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
MONTHS = "FGHJKMNQUVXZ"
NAMES_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def last_trade(year, month):
    """NYMEX CL: 3 business days before the 25th of the prior month (4 if the 25th is not a business day)."""
    py, pm = (year, month - 1) if month > 1 else (year - 1, 12)
    d25 = dt.date(py, pm, 25)
    not_bd = d25.weekday() >= 5 or (pm == 12)          # Dec 25 is a holiday
    days = pd.bdate_range(end=d25 - dt.timedelta(days=1), periods=10)
    return days[-(4 if not_bd else 3)].date()


def close(ticker):
    d = yf.download(ticker, period="10d", interval="1d", progress=False, auto_adjust=False)
    if not len(d):
        return None, None
    c = d["Close"].iloc[:, 0] if isinstance(d.columns, pd.MultiIndex) else d["Close"]
    return float(c.iloc[-1]), c.index[-1].date()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=31.0)
    ap.add_argument("--risk", choices=["medium", "high"], default="medium")
    a = ap.parse_args()
    today = dt.date.today()

    # the first two contracts that are not about to expire
    chain, y, m = [], today.year, today.month
    while len(chain) < 3:
        m += 1
        if m > 12:
            y, m = y + 1, 1
        lt = last_trade(y, m)
        if np.busday_count(today, lt) >= 5:
            chain.append((y, m, lt))
    px = []
    for y, m, lt in chain:
        p, d = close(f"CL{MONTHS[m - 1]}{str(y)[2:]}.NYM")
        px.append((y, m, lt, p, d))
    (y1, m1, lt1, p1, d1), (y2, m2, _, p2, _), (y3, m3, _, p3, _) = px
    spread = p1 - p2

    uso = yf.download("USO", period="3mo", interval="1d", progress=False, auto_adjust=True)
    uc = uso["Close"].iloc[:, 0] if isinstance(uso.columns, pd.MultiIndex) else uso["Close"]
    rv = float(uc.pct_change().tail(20).std() * np.sqrt(252))
    ovx, _ = close("^OVX")

    target = 0.5 if a.risk == "medium" else 1.0
    exposure = min(3.0, target / rv)                    # account multiple held in oil
    barrels = exposure * a.equity / p1
    long = spread > 0

    print(f"📅 {d1}  (آخر إغلاق)")
    print(f"المنحنى: {NAMES_AR[m1-1]} {p1:.2f} | {NAMES_AR[m2-1]} {p2:.2f} | {NAMES_AR[m3-1]} {p3:.2f}")
    print(f"الفرق ({NAMES_AR[m1-1]} − {NAMES_AR[m2-1]}) = {spread:+.2f}$  →  {'Backwardation' if long else 'Contango'}")
    print(f"التذبذب: آخر 20 يوم {rv:.0%} في السنة | مؤشر الخوف OVX {ovx:.1f}")
    if long:
        print(f"الإشارة: 🟢 شراء (LONG). لو إنت داخل شراء، خليك.")
        print(f"الحجم لحساب {a.equity:.0f}$ (مخاطرة {'متوسطة' if a.risk == 'medium' else 'عالية'}): "
              f"{barrels:.2f} برميل، يعني كل 1$ حركة في البترول = {barrels:.2f}$ في حسابك")
    else:
        print("الإشارة: ⚪ برّه (FLAT). اقفل أي شراء ومتفتحش صفقة.")
    print(f"العقد الأول ({NAMES_AR[m1-1]}) آخر تداول له حوالي {lt1}. قبلها بـ 5 أيام عمل الحساب بيتنقل للعقد اللي بعده.")


if __name__ == "__main__":
    main()
