"""python test_project.py  - leakage, calendar-gap, category and weather-join checks."""
import numpy as np
import pandas as pd
from core import *

days = pd.date_range("2025-01-01", periods=30)
raw = pd.DataFrame(dict(station="s", name="n", city="c", state="t", date=days,
                        pm25=np.arange(30) + 10.0, pm10=50.0)).drop(index=10)
d = features(clean(raw))
assert len(d) == 30, "missing days must be re-inserted"

# no leakage: changing the future must not change past features
changed = raw.copy()
changed.loc[changed.date > days[20], "pm25"] = 500
e = features(clean(changed))
pd.testing.assert_frame_equal(d[d.date <= days[20]][BASE[:12]], e[e.date <= days[20]][BASE[:12]])

x = frame(d, 3)
assert x.loc[0, "y"] == 13 and x.loc[0, "target_date"] == days[3]
assert list(category(np.array([30, 31, 90, 91, 251]))) == ["Good", "Satisfactory", "Moderate", "Poor", "Severe"]

wx = pd.DataFrame({"date": days, "city": "c", "state": "t", **{c: np.arange(30.0) for c in WX}})
w = frame(d, 2, wx)
assert w.loc[0, "now_wind"] == 0 and w.loc[0, "tgt_wind"] == 2 and set(columns(True)) <= set(w)
import live
st = pd.DataFrame({"name": ["Pusa, Delhi - DPCC", "Pusa, Delhi - IITM", "ITO, Delhi - CPCB"]})
m = live.matcher(st)
assert m("Pusa, Delhi - IITM").name.endswith("IITM") and m("Pusa, Delhi-DPCC").name.endswith("DPCC")
assert m("Pusa, Delhi") is None and m("Pusa, Delhi - IMD") is None
assert m("ITO, Delhi").name.startswith("ITO")

# parity: a 20-day live window must give the same origin-day features as full history
long = pd.DataFrame(dict(station="s", name="n", city="c", state="t", pm10=50.0,
                         date=pd.date_range("2025-01-01", periods=90),
                         pm25=np.random.default_rng(0).uniform(20, 200, 90)))
full, short = features(clean(long)).tail(1), features(clean(long.tail(20))).tail(1)
np.testing.assert_allclose(full[BASE[:12]], short[BASE[:12]])
assert is_poor(90.4) == (category(np.array([90.4]))[0] == "Poor")
print("all checks passed")

import aqi
one = pd.DataFrame([{**{p: np.nan for p in aqi.P}, "pm25": 45.0, "no2": 200.0, "o3": 40.0}])
assert aqi.overall(one)[0] == 220, "worst sub-index wins"
assert np.isnan(aqi.overall(one.assign(o3=np.nan))[0]), "needs 3 pollutants"
assert np.isnan(aqi.overall(one.assign(pm25=np.nan, so2=10.0))[0]), "needs a PM"
hrs = pd.DataFrame(dict(station="s", time=pd.date_range("2025-01-01", periods=24, freq="h"),
                        **{p: 10.0 for p in aqi.P}))
hrs.loc[8:15, "o3"] = 100.0
day = aqi.daily_from_hourly(hrs)
assert day.o3[0] == 100 and day.pm25[0] == 10
assert np.isnan(aqi.daily_from_hourly(hrs.head(15)).pm25[0]), "needs 16 hours"
print("AQI checks passed")
