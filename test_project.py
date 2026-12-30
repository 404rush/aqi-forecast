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

# AQI: changing the future must not change past features
import tempfile
from pathlib import Path
days = pd.date_range("2026-01-01", periods=30)
rng = np.random.default_rng(1)
fake = pd.concat([pd.DataFrame(dict(station=s, name=s, city="c", state="t", date=days,
                                    **{p: rng.uniform(5, 40, 30) for p in aqi.P}))
                  for s in ("a", "b")], ignore_index=True)
for p in ("pm25", "pm10"):
    fake[p] *= 6

with tempfile.TemporaryDirectory() as tmp:
    aqi.DAILY = Path(tmp) / "daily.parquet"
    fake.to_parquet(aqi.DAILY)
    past = aqi.frame(aqi.table(), "aqi", 1)
    changed = fake.copy()
    changed.loc[changed.date > days[20], list(aqi.P)] *= 3
    changed.to_parquet(aqi.DAILY)
    after = aqi.frame(aqi.table(), "aqi", 1)
    old = past.date <= days[20]
    pd.testing.assert_frame_equal(past.loc[old, aqi.COLS], after.loc[old, aqi.COLS])

    # end to end with the saved models and reports, on made-up data
    fake.to_parquet(aqi.DAILY)
    aqi.forecast(None, True, save=Path(tmp) / "out.csv")
    out = pd.read_csv(Path(tmp) / "out.csv")
    assert len(out) == 6 and out.aqi.between(0, 500).all()
    assert ((out.low <= out.aqi) & (out.aqi <= out.high)).all()
    assert not (out.early_warning & out.watch).any()
    assert set(out.likely_driver) <= set(aqi.P)
print("AQI leakage and forecast checks passed")

# network code, with fake responses
import requests, now
from unittest import mock
import importlib.util
spec = importlib.util.spec_from_file_location("page", Path(__file__).parent / "site.py")
page = importlib.util.module_from_spec(spec); spec.loader.exec_module(page)

class Reply:
    def __init__(self, code, results=()):
        self.status_code, self.results = code, list(results)
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)
    def json(self):
        return {"results": self.results}

with mock.patch.dict("os.environ", {"OPENAQ_API_KEY": "x"}), mock.patch.object(live.time, "sleep"):
    with mock.patch.object(live.requests, "get",
                           side_effect=[requests.ConnectionError(), Reply(429), Reply(200, [1])]):
        assert live.api("/x") == [1]

    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    stations = pd.DataFrame([dict(station=f"s{i}", name=f"Site {i}, C - X", city="c", state="t")
                             for i in range(20)])
    def fake_api(path, **params):
        if path == "/locations":
            return [{"name": f"Site {i}, C - X", "sensors": [{"id": i, "parameter": {"name": "pm25"}}]}
                    for i in range(20)]
        if path == "/sensors/0/days":
            raise requests.HTTPError(response=Reply(500))
        day = str((today - pd.Timedelta(days=1)).date())
        return [{"value": 50, "period": {"datetimeFrom": {"local": day}}}]
    with mock.patch.object(live, "api", fake_api):
        assert live.openaq_history(stations).station.nunique() == 19, "one bad station is skipped"

stamp = "02-01-2027 06:00:00"
rec = [dict(state="S", city="C", station="A", pollutant_id=p, avg_value=v, last_update=stamp)
       for p, v in (("PM2.5", "210"), ("NO2", "40"), ("CO", "30"), ("SO2", "NA"))]
t = now.current_aqi(rec, pd.Timestamp("2027-01-02 07:00"))
assert t.aqi[0] == 210 and t.category[0] == "Poor" and t.main_pollutant[0] == "PM2.5"
assert now.current_aqi(rec, pd.Timestamp("2027-01-03 07:00")).empty, "old readings are dropped"
fc = pd.DataFrame([dict(city="<b>x", name="n", target_date="2027-01-02", pm25=95.0,
                        category="Poor", early_warning=True)])
html = page.build(fc, t)
assert "AQI now" in html and "&lt;b&gt;x" in html and "<b>x" not in html
assert "1 of 1 station forecast Poor or worse" in html and "1 stations" not in html
assert "61–90" in html and "data.gov.in." in html and "not yet measured" in html
late = page.build(pd.concat([fc, fc.assign(target_date="2027-01-04")]), None,
                  now=pd.Timestamp("2027-01-03 07:00", tz="Asia/Kolkata"))
assert "on 04 January" in late and "<br>past" in late and "data.gov.in" not in late
print("network and page checks passed")

# weather forecasts replace the base ones only where weather exists
series = pd.DataFrame([dict(station=i, name=i, city=c, state=st, date=day, pm25=v, pm10=80.0)
                       for i, c, st in (("a", "Delhi", "Delhi"), ("b", "Elsewhere", "X"))
                       for v, day in zip(rng.uniform(20, 200, 20), pd.date_range("2027-01-01", periods=20))])
d = features(clean(series))
wx = pd.DataFrame({"date": pd.date_range("2027-01-01", periods=30), "city": "Delhi", "state": "Delhi",
                   **{c: 1.0 for c in WX}})
end = d.date.max()
base = live.predict(d, end, ROOT / "models")
both = live.combine(base, live.predict(d, end, ROOT / "models/weather", wx))
assert len(both) == 6 and set(both[both.station == "a"].model) == {"weather"}
assert set(both[both.station == "b"].model) == {"base"} and both.pm25_base.notna().all()
assert len(live.combine(base, None)) == 6

# scoring the forecast log
import score
with tempfile.TemporaryDirectory() as tmp:
    both.to_csv(Path(tmp) / "2027-01-22.csv", index=False)      # issued 2 days after the data
    truth = pd.DataFrame([dict(station=i, date=day, pm25=100.0) for i in ("a", "b")
                          for day in pd.date_range("2027-01-19", periods=8)])
    scored = score.join(tmp, truth)
    assert set(scored.lead) == {0, 1} and len(scored) == 4, "dates before the issue date are not forecasts"
    assert score.summary(scored).weather_n.tolist() == [1, 1]
print("weather, coverage and scoring checks passed")
