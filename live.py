"""Forecast the next 1-3 days.
python live.py --offline --city Delhi   from the last day in the CPCB file (no key)
python live.py --city Delhi             from OpenAQ (needs OPENAQ_API_KEY)"""
import argparse, json, os, re, time
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb
from core import *

API = "https://api.openaq.org/v3"

def api(path, **params):
    r = requests.get(API + path, params=params, timeout=60,
                     headers={"X-API-Key": os.environ["OPENAQ_API_KEY"]})
    r.raise_for_status()
    time.sleep(1.1)                      # stay under the free rate limit
    return r.json()["results"]

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower().split(" - ")[0])

def openaq_history(stations):
    """Last 20 complete days for stations matched to CPCB names."""
    locs, page = [], 1
    while True:
        batch = api("/locations", iso="IN", limit=1000, page=page)
        locs += batch
        if len(batch) < 1000:
            break
        page += 1
    lookup = {norm(r.name): r for r in stations.itertuples(index=False)}
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    rows, seen = [], set()
    # newest first: OpenAQ keeps dead duplicates of many stations
    locs.sort(key=lambda l: (l.get("datetimeLast") or {}).get("utc", ""), reverse=True)
    for loc in locs:
        st = lookup.get(norm(loc["name"]))
        if st is None or st.station in seen:
            continue
        seen.add(st.station)
        series = {}
        for s in loc["sensors"]:
            p = s["parameter"]["name"]
            if p not in ("pm25", "pm10"):
                continue
            res = api(f"/sensors/{s['id']}/days", limit=100,
                      date_from=str((today - pd.Timedelta(days=20)).date()),
                      date_to=str(today.date()))
            for x in res:
                day = pd.Timestamp(x["period"]["datetimeFrom"]["local"][:10])
                # require 16 of 24 hours of data
                if day < today and (x.get("coverage") or {}).get("percentComplete", 100) >= 66:
                    series.setdefault(day, {})[p] = x["value"]
        for day, v in series.items():
            rows.append(dict(station=st.station, name=st.name, city=st.city, state=st.state,
                             date=day, pm25=v.get("pm25", np.nan), pm10=v.get("pm10", np.nan)))
    if not rows:
        raise SystemExit("No OpenAQ data matched. Check the city name and the station matching.")
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    meta = json.loads((ROOT / "models/meta.json").read_text())
    hist = load_history()
    if a.city:
        states = hist[hist.city.str.lower() == a.city.lower()].state.unique()
        if len(states) == 0:
            raise SystemExit(f"Unknown city: {a.city}")
        hist = hist[hist.state.isin(states)]
    if a.offline:
        recent = hist[hist.date > hist.date.max() - pd.Timedelta(days=30)]
    else:
        recent = openaq_history(hist[["station", "name", "city", "state"]].drop_duplicates("station"))
    d = features(clean(recent))
    origin = d.date.max()
    wx = None
    if meta["weather"]:
        if a.offline:
            wx = pd.read_parquet(ROOT / "data/weather.parquet")
        else:
            import weather
            wx = weather.live(d[["city", "state"]].drop_duplicates().itertuples(index=False))
    out = []
    for h in HORIZONS:
        x = frame(d, h, wx)
        x = x[(x.date == origin) & x.lag0.notna()]
        model = lgb.Booster(model_file=str(ROOT / f"models/h{h}.txt"))
        z = x.lag0 + model.predict(x[meta["columns"]])
        lo, hi = meta["results"][f"day+{h}"]["interval"]
        pm = np.expm1(z).clip(0)
        out.append(x[["city", "name", "target_date"]].assign(
            pm25=pm.round(1), low=np.expm1(z + lo).clip(0).round(1),
            high=np.expm1(z + hi).round(1), sub_index=sub_index(pm).round(),
            category=category(pm)))
    res = pd.concat(out)
    if a.city:
        res = res[res.city.str.lower() == a.city.lower()]
    res = res.sort_values(["city", "name", "target_date"])
    res.to_csv(ROOT / "reports/forecast.csv", index=False)
    print(f"Data up to {origin.date()}")
    print(res.head(30).to_string(index=False))

if __name__ == "__main__":
    main()
