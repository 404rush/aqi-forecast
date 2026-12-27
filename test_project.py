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
print("all checks passed")
