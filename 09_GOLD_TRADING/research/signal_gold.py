"""Today's gold plan for the cent account: the holiday trade (main) and the trend position (only if the swap allows).

    python3 signal_gold.py                       # 31$ account, medium risk
    python3 signal_gold.py --equity 45 --risk high
    python3 signal_gold.py --oz-per-lot 1 --min-lot 0.01    # MT5 -> XAUUSDc -> Specification: Contract size and
                                                            # Minimal volume (the defaults are a cent account's)
    python3 signal_gold.py --swap-free yes                  # the account pays no swap on gold: trend part on
    python3 signal_gold.py --year-end-only                  # Christmas and New Year only

Holiday trade (holiday_gold.py, holiday_timing_gold.py, plan_gold.py): before each CME/NYSE holiday, buy at 16:00 New
York (23:00 Cairo) on the trading day BEFORE the last trading day before the holiday, and sell at 03:00 New York
(10:00 Cairo) on the first trading day after it. Exness XAUUSDc, 2015-2026, 105 holidays: +0.36% a holiday after the
spread (t 3.3), up in 10 of 12 years; 109 of 110 nearby entry/exit times were positive in both halves; GLD's daily
version over 2004-2014, years the timing grid never saw: +0.52% a holiday. Against normal days near each holiday
(holiday_placebo_gold.py) the strong part is Christmas and New Year: +0.5% to +1.3% more than the days around them in
each of four samples (Exness 2015-2020, 2021-2026, GLD 2004-2014, 2015-2026), 20 of 21 up on Exness; the other eight
holidays are positive in all four but strong in none. --year-end-only keeps the two. Size: exposure = min(cap,
target / realised vol).
Trend (strategies_daily.py): long while gold is above its level 126 sessions ago, sized to a lower target. It holds
gold for months, so a swap of 3-6% a year eats much of it (plan_gold.py); shown only with --swap-free yes.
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
DAYS_AR = ["الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "السبت", "الحد"]
HOLIDAY_LEVELS = {"low": (0.25, 3.0), "medium": (0.5, 3.0), "high": (1.0, 6.0)}
TREND_LEVELS = {"low": (0.15, 1.5), "medium": (0.25, 2.5), "high": (0.5, 4.0)}
YEAR_END = {"Christmas", "NewYear"}


def download(ticker, **kw):
    """yfinance with two retries: Yahoo sometimes refuses for a while (429, too many requests)."""
    for wait in (0, 5, 20):
        time.sleep(wait)
        try:
            d = yf.download(ticker, progress=False, auto_adjust=False, **kw)
        except Exception:                                            # noqa: BLE001
            d = None
        if d is not None and len(d):
            c = d["Close"].iloc[:, 0] if isinstance(d.columns, pd.MultiIndex) else d["Close"]
            return c.dropna()
    return None


def trading_days(a, b):
    hol = nymex_holidays(str(a), str(b))
    d = pd.bdate_range(a, b)
    return d[~d.isin(hol.index)], hol


def holiday_trades(today, n=3, year_end_only=False):
    """Next holiday trades: (entry day, exit day, holiday name, holiday date)."""
    td, hol = trading_days(today - dt.timedelta(days=15), today + dt.timedelta(days=800))
    out = []
    for h, name in hol.items():
        if year_end_only and name not in YEAR_END:
            continue
        j = td.searchsorted(h) - 1                      # last trading day before the holiday
        if j < 1 or j + 1 >= len(td):
            continue
        pre, entry, exit_ = td[j].date(), td[j - 1].date(), td[j + 1].date()
        if (h.date() - pre).days > 4 or (td[j + 1].date() - h.date()).days > 4:
            continue
        if exit_ >= today and all(o[1] != exit_ for o in out):
            out.append((entry, exit_, name, h.date()))
    return out[:n]


def cairo(day, hhmm, clock_only=False):
    t = dt.datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=NY)
    c = t.astimezone(CAIRO)
    if clock_only:
        return c.strftime("%H:%M")
    return f"{DAYS_AR[c.weekday()]} {c.day}/{c.month} الساعة {c.strftime('%H:%M')} بتوقيت القاهرة"


def size_text(expo, a, price):
    """Exposure -> ounces -> lots, in whole steps of the smallest order."""
    step_oz = a.min_lot * a.oz_per_lot
    oz = expo * a.equity / price
    steps = int(round(oz / step_oz))
    if steps < 1:
        k = step_oz / oz if oz > 0 else np.inf
        return None, (f"الحجم المطلوب {oz:.4f} أونصة، وده أصغر من أقل لوت ({a.min_lot:g} لوت = {step_oz:g} أونصة، "
                      f"يعني {k:.1f} مرة قد المطلوب). متدخلش")
    lots = steps * a.min_lot
    real = steps * step_oz * price / a.equity
    dec = max(2, int(np.ceil(-np.log10(a.min_lot) - 1e-9)))
    return lots, f"{lots:.{dec}f} لوت = {steps * step_oz:g} أونصة (يعني {real:.1f} مرة قد حسابك)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=31.0)
    ap.add_argument("--risk", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--oz-per-lot", type=float, default=1.0, help="ounces in 1 lot (MT5: Specification -> Contract size; "
                                                                  "a cent account shows 100 for 1 cent lot = 1 oz in dollars)")
    ap.add_argument("--min-lot", type=float, default=0.01, help="smallest lot and lot step (MT5: Minimal volume)")
    ap.add_argument("--swap-free", choices=["yes", "no", "unknown"], default="unknown")
    ap.add_argument("--year-end-only", action="store_true", help="list Christmas and New Year only")
    a = ap.parse_args()
    today = dt.date.today()

    gc = download("GC=F", period="1y", interval="1d")
    gl = download("GLD", period="1y", interval="1d")
    if gc is None or gl is None or len(gl) < 130:
        sys.exit("⚠️ ياهو مش بيرد دلوقتي (أو رافض الطلبات). استنى 10 دقايق وجرّب تاني.")
    price = float(gc.iloc[-1])
    rv = float(np.log(gc).diff().tail(20).std() * np.sqrt(252))
    trend_up = bool(gl.iloc[-1] > gl.iloc[-127])
    print(f"📅 النهارده {today}. الدهب {price:,.0f} دولار للأونصة (آخر إقفال {gc.index[-1].date()}). "
          f"تقلب آخر 20 يوم: {rv:.0%} في السنة.")

    tgt, cap = HOLIDAY_LEVELS[a.risk]
    lots, txt = size_text(min(cap, tgt / rv), a, price)
    tgt_hi, cap_hi = HOLIDAY_LEVELS["high"]
    hi_lots, hi_txt = size_text(min(cap_hi, tgt_hi / rv), a, price)
    print(f"\n🟡 صفقة الأجازات (الأساس). الحجم ({a.risk}): {txt}")
    for entry, exit_, name, h in holiday_trades(today, year_end_only=a.year_end_only):
        nm = HOL_AR.get(name, name)
        strong = name in YEAR_END
        tag = "⭐ الأقوى: كسبت 20 مرة من 21" if strong else "أضعف: ممكن تكون صدفة، اختياري"
        print(f"  • أجازة {nm} ({h}) [{tag}]: اشتري {cairo(entry, '16:00')} (أو من {cairo(entry, '15:00', True)} لـ "
              f"{cairo(entry, '16:30', True)})، وبيع {cairo(exit_, '03:00')} (أو من {cairo(exit_, '02:00', True)} لـ "
              f"{cairo(exit_, '06:00', True)}).")
        if strong and a.risk != "high" and hi_lots and hi_lots > (lots or 0):
            print(f"    لو عايز مخاطرة أعلى في الصفقة دي بالذات: {hi_txt}.")
    print("  النتيجة كانت قريبة في كل الأوقات دي (holiday_timing_gold.py).")
    print("  من غير ستوب: الصفقة اتعملت كده في الاختبار. أسوأ مرة في كل الأجازات نزلت 4% في سعر الدهب، "
          "وفي الكريسماس ورأس السنة −0.4% بس.")

    tgt, cap = TREND_LEVELS[a.risk]
    print("\n📈 مركز الاتجاه (اختياري):", "الدهب فوق مستواه من 6 شهور، يعني الاتجاه طالع." if trend_up
          else "الدهب تحت مستواه من 6 شهور، يعني الاتجاه نازل: مفيش مركز.")
    if a.swap_free == "yes" and trend_up:
        lots, txt = size_text(min(cap, tgt / rv), a, price)
        print(f"  خليك شاري: {txt}. راجعه مرة في اليوم بعد الساعة 23:00 بتوقيت القاهرة.")
    elif trend_up:
        print("  مش هحسبه غير لما نعرف السواب على الدهب في حسابك: لو بتدفع 3-6% في السنة، بياكل جزء كبير من مكسبه. "
              "ابعتلي Swap long من MT5 (XAUUSDc ← Specification)، أو شغّل --swap-free yes لو حسابك من غير سواب.")
    print("\n⚠️ قبل أي صفقة: اتأكد من مواعيد Exness في الأجازات (ممكن تقفل بدري)، ومن حجم اللوت في Specification.")


if __name__ == "__main__":
    main()
