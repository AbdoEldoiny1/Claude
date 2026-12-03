"""Exchange-holiday calendar: CME Group (NYMEX and COMEX share it; NYSE has the same regular holidays). Fixed in advance, so no look-ahead."""
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)


class NYMEX(AbstractHolidayCalendar):
    rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
             Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def nymex_holidays(start="1985-01-01", end="2027-12-31"):
    h = NYMEX().holidays(start, end, return_name=True)
    return h[h.index.dayofweek < 5]


def pre_holiday_days(idx, max_gap_days=4):
    """For a DatetimeIndex of trading days: the last trading day strictly before each holiday -> holiday name."""
    import pandas as pd
    out = {}
    for h, name in nymex_holidays().items():
        if h <= idx[0] or h > idx[-1]:
            continue
        j = idx.searchsorted(h) - 1
        if j >= 1 and (h - idx[j]).days <= max_gap_days:
            out.setdefault(idx[j], name)
    return pd.Series(out, dtype=object)


def post_holiday_days(idx, max_gap_days=4):
    """The first trading day strictly after each holiday -> holiday name."""
    import pandas as pd
    out = {}
    for h, name in nymex_holidays().items():
        if h < idx[0] or h >= idx[-1]:
            continue
        j = idx.searchsorted(h, side="right")
        if j < len(idx) and (idx[j] - h).days <= max_gap_days:
            out.setdefault(idx[j], name)
    return pd.Series(out, dtype=object)
