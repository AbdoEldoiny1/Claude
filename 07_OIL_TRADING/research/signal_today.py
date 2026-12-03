"""Today's signal for the final oil strategy (carry, long only, sized by volatility) + the pre-holiday trade.

    python3 signal_today.py                 # $31 account, medium risk
    python3 signal_today.py --equity 45 --risk high
    python3 signal_today.py --risk low --holiday-risk high   # carry small, holiday trade bigger
    python3 signal_today.py --lot-barrels 1000    # also in lots: barrels in 1 lot = "Contract size" in MT5's
                                                  # Specification of the symbol (USOIL); --min-lot 0.01 is the step

Rule (tested in carry_final.py):
  - front WTI future above the next one (backwardation)  -> be LONG
  - front below or equal to the next one (contango)      -> be FLAT (no position)
  - size: the account should swing about 25% a year (low), 50% (medium) or 100% (high);
    with oil's current volatility that gives the barrels below.
The front contract switches to the next one 5 business days before its last trading day,
roughly when CFD brokers roll.

Pre-holiday trade (holiday_effect.py, calendar_micro.py, holiday_overlay.py, exness_practical.py):
  on the last session before a NYMEX holiday, buy at 11:00 New York and sell just before the 14:30 settlement.
  Skipped when that session closes early (Dec 24, Jul 3): no rise in it in 40 years (holiday_mechanism.py), and
  Exness stopped quoting at 13:00-13:30 New York on Dec 24 (2019-2025), so the trade could be stuck over the
  holiday. Same size as the carry position unless --holiday-risk says otherwise, added on top of it.
  40 years of daily data: the rise is in that last session (+0.47% per trade before costs, 62% winners, ~10 a year).
  Exness's own bid/ask, 2019-2026 (67 trades): 11:00 -> 14:25 made +0.45% a trade after the spread, 69% winners,
  in both halves, with half the swings of the old overnight version (in at 14:25 the session before).
"""
import argparse
import datetime as dt
import os
import sys
import time
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calendars import nymex_holidays  # noqa: E402
NY, CAIRO = ZoneInfo("America/New_York"), ZoneInfo("Africa/Cairo")
HOL_AR = {"Christmas": "الكريسماس", "NewYear": "رأس السنة", "Birthday of Martin Luther King, Jr.": "مارتن لوثر كينج",
          "Washington's Birthday": "يوم الرؤساء", "Good Friday": "الجمعة العظيمة", "Memorial Day": "يوم الذكرى",
          "Juneteenth": "جونتينث", "July4": "4 يوليو", "Labor Day": "عيد العمال", "Thanksgiving Day": "عيد الشكر"}
MONTHS = "FGHJKMNQUVXZ"
NAMES_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def last_trade(year, month):
    """NYMEX CL: 3 business days before the 25th of the prior month (4 if the 25th is not a business day)."""
    py, pm = (year, month - 1) if month > 1 else (year - 1, 12)
    d25 = pd.Timestamp(py, pm, 25)
    bd = pd.bdate_range(d25 - pd.Timedelta(days=40), d25)
    bd = bd[~bd.isin(nymex_holidays(str(bd[0].date()), str(d25.date())).index)]
    prior = bd[bd < d25]
    return (prior[-3] if d25 in bd else prior[-4]).date()


def download(ticker, **kw):
    """yfinance with two retries: Yahoo sometimes refuses for a while (429, too many requests)."""
    for wait in (0, 5, 20):
        time.sleep(wait)
        try:
            d = yf.download(ticker, progress=False, **kw)
        except Exception:
            d = None
        if d is not None and len(d):
            return d
    return None


def no_data():
    sys.exit("⚠️ ياهو مش بيرد دلوقتي (أو رافض الطلبات). استنى 10 دقايق وجرّب تاني.")


def close(ticker):
    d = download(ticker, period="10d", interval="1d", auto_adjust=False)
    if d is None:
        return None, None
    c = d["Close"].iloc[:, 0] if isinstance(d.columns, pd.MultiIndex) else d["Close"]
    return float(c.iloc[-1]), c.index[-1].date()


def holiday_trades(today, n=3):
    """Next pre-holiday trades: (entry date, exit date, holiday name, holiday date), on NYMEX trading days."""
    hol = nymex_holidays(str(today - dt.timedelta(days=10)), str(today + dt.timedelta(days=400)))
    tdays = pd.bdate_range(today - dt.timedelta(days=10), today + dt.timedelta(days=400))
    tdays = tdays[~tdays.isin(hol.index)]
    out = []
    for h, name in hol.items():
        j = tdays.searchsorted(h) - 1
        if j < 1:
            continue
        exit_day, entry_day = tdays[j].date(), tdays[j - 1].date()
        if exit_day >= today and (h.date() - exit_day).days <= 4 and all(o[1] != exit_day for o in out):
            out.append((entry_day, exit_day, name, h.date()))
    return out[:n]


def cairo(day, hhmm="14:25"):
    t = dt.datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=NY)
    return t.astimezone(CAIRO).strftime("%H:%M")


def lots_text(barrels, a):
    """The size in the broker's lots, if the contract size was given."""
    if a.lot_barrels <= 0:
        return ""
    lots = barrels / a.lot_barrels
    q = round(lots / a.min_lot) * a.min_lot
    if q < a.min_lot / 2:
        smallest = a.min_lot * a.lot_barrels
        k = smallest / barrels
        return (f". باللوت: {lots:.4f}، وده أصغر من أقل لوت ({a.min_lot:g} لوت = {smallest:g} برميل، يعني {k:.0f} "
                f"{'ضعف' if k >= 10.5 else 'أضعاف'} الحجم ده). متدخلش بأقل لوت، المخاطرة هتبقى أضعاف المطلوب")
    extra = f"، يعني أكبر من المطلوب بـ {q / lots - 1:.0%}" if q > lots * 1.25 else ""
    dec = max(2, int(np.ceil(-np.log10(a.min_lot) - 1e-9)))       # as many decimals as the lot step has
    return f". باللوت: {q:.{dec}f} (المظبوط {lots:.4f}{extra})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=31.0)
    ap.add_argument("--risk", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--holiday-risk", choices=["low", "medium", "high"], default=None,
                    help="size of the pre-holiday trade alone (default: as --risk). It lasts a few hours and is out "
                         "before the closure, so it can take more risk than the carry (plan_exness.py)")
    ap.add_argument("--lot-barrels", type=float, default=0.0, help="barrels in 1 lot (MT5: Specification -> Contract size)")
    ap.add_argument("--min-lot", type=float, default=0.01, help="smallest lot and lot step (MT5: Minimal volume / Volume step)")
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
        if p is None:
            no_data()
        px.append((y, m, lt, p, d))
    (y1, m1, lt1, p1, d1), (y2, m2, _, p2, _), (y3, m3, _, p3, _) = px
    spread = p1 - p2

    uso = download("USO", period="3mo", interval="1d", auto_adjust=True)
    if uso is None:
        no_data()
    uc = uso["Close"].iloc[:, 0] if isinstance(uso.columns, pd.MultiIndex) else uso["Close"]
    rv = float(uc.pct_change().tail(20).std() * np.sqrt(252))
    ovx, _ = close("^OVX")

    target = {"low": 0.25, "medium": 0.5, "high": 1.0}[a.risk]
    exposure = min(3.0, target / rv)                    # account multiple held in oil
    barrels = exposure * a.equity / p1
    long = spread > 0

    print(f"📅 {d1}  (آخر إغلاق)")
    print(f"المنحنى: {NAMES_AR[m1-1]} {p1:.2f} | {NAMES_AR[m2-1]} {p2:.2f} | {NAMES_AR[m3-1]} {p3:.2f}")
    print(f"الفرق ({NAMES_AR[m1-1]} − {NAMES_AR[m2-1]}) = {spread:+.2f}$  →  {'Backwardation' if long else 'Contango'}")
    print(f"التذبذب: آخر 20 يوم {rv:.0%} في السنة | مؤشر الخوف OVX " + (f"{ovx:.1f}" if ovx else "مش متاح"))
    if long:
        print(f"الإشارة: 🟢 شراء (LONG). لو إنت داخل شراء، خليك.")
        print(f"الحجم لحساب {a.equity:.0f}$ (مخاطرة { {'low': 'منخفضة', 'medium': 'متوسطة', 'high': 'عالية'}[a.risk] }): "
              f"{barrels:.2f} برميل، يعني كل 1$ حركة في البترول = {barrels:.2f}$ في حسابك{lots_text(barrels, a)}")
    else:
        print("الإشارة: ⚪ برّه (FLAT). اقفل أي شراء ومتفتحش صفقة.")
    print(f"العقد الأول ({NAMES_AR[m1-1]}) آخر تداول له حوالي {lt1}. قبلها بـ 5 أيام عمل الحساب بيتنقل للعقد اللي بعده.")
    if long:
        print(f"⚠️ يوم التحويل ده الفرق حوالي {spread * barrels:.2f}$ على حجمك. اتأكد إن البروكر بيرجّعه (Rollover adjustment)، "
              "ولو مش بيرجّعه اقفل الصفقة قبل التحويل وافتحها بعده (roll_adjustment.py).")
        print("   لو البروكر Exness: مفيش قفزة يوم التحويل، السعر بيتنقل للعقد الجديد بالتدريج كل يوم. "
              "فمكسب الـ Backwardation مش في السعر، وبييجي من الـ Swap بس (exness_price_construction.py).")

    h_target = {"low": 0.25, "medium": 0.5, "high": 1.0}[a.holiday_risk or a.risk]
    hb = min(3.0, h_target / rv) * a.equity / p1
    print("\n🎯 صفقة ما قبل الإجازة (شراء كام ساعة في نفس اليوم، فوق صفقة الـ carry لو موجودة):")
    for entry_day, exit_day, name, h in holiday_trades(today):
        tag = "  ⬅️ النهارده!" if today in (entry_day, exit_day) else ""
        if (exit_day.month, exit_day.day) in {(12, 24), (7, 3)}:           # a short session: skipped
            print(f"  • {HOL_AR.get(name, name)} ({h}): ⛔ متدخلش يوم {exit_day}. السوق بيقفل بدري "
                  f"(Exness وقف بين {cairo(exit_day, '13:00')} و{cairo(exit_day, '13:30')} القاهرة في السنين اللي فاتت)، "
                  f"واليوم ده مفيهوش صعود في 40 سنة. ولو دخلت ممكن الصفقة تتحبس جوه الإجازة.{tag}")
            continue
        print(f"  • {HOL_AR.get(name, name)} ({h}): يوم {exit_day} اشتري الساعة {cairo(exit_day, '11:00')} بتوقيت القاهرة "
              f"(أو أي وقت من {cairo(exit_day, '10:40')} لـ {cairo(exit_day, '11:20')}) "
              f"وبيع الساعة {cairo(exit_day, '14:25')}. الحجم {hb:.2f} برميل{lots_text(hb, a)}.{tag}")
    print("  ℹ️ قبل أي صفقة إجازة بص على إعلان Exness بمواعيد الإجازات. لو البترول هيقفل قبل ميعاد البيع "
          "(حصل مرة يوم 31 ديسمبر 2019)، اقفل الصفقة قبل قفلهم بربع ساعة.")


if __name__ == "__main__":
    main()
