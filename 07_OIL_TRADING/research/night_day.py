"""Night vs day in oil: does the money come while the US stock market is shut?

In stocks most of the return comes overnight (close -> next open). Is there anything like it in oil?
USO (an ETF that holds front WTI futures), 2006-2026: overnight = previous close (16:00 New York) -> open (9:30),
daytime = open -> close. IS 2006-2015, OOS 2016-2026. 2020-03-15 .. 2020-06-15 left out (negative prices).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
u = pd.read_csv(os.path.join(ROOT, "data", "USO_1d.csv"), parse_dates=["Date"]).set_index("Date").sort_index()
u = u[(u.index < "2020-03-15") | (u.index > "2020-06-15")]
night = (u.Open / u.Close.shift(1) - 1).dropna()
day = (u.Close / u.Open - 1).reindex(night.index)
tt = lambda x: round(float(x.mean() / x.std() * np.sqrt(len(x))), 2)
pct = lambda x: round(float(x.mean() * 100), 3)
res = {}
for name, x in (("night_close_to_open", night), ("day_open_to_close", day)):
    a, b = x[x.index < "2016"], x[x.index >= "2016"]
    res[name] = dict(all_mean_pct=pct(x), all_t=tt(x), IS_2006_2015_mean_pct=pct(a), IS_t=tt(a),
                     OOS_2016_2026_mean_pct=pct(b), OOS_t=tt(b))
res["night_by_weekday"] = {d: dict(mean_pct=pct(g), t=tt(g), n=int(len(g)))
                           for d, g in zip(["Mon", "Tue", "Wed", "Thu", "Fri"], [night[night.index.dayofweek == k] for k in range(5)])}
json.dump(res, open(os.path.join(ROOT, "results", "night_day.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
