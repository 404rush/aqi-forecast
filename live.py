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
    """Retries rate limits, server errors and network errors. Other errors raise at once."""
    for wait in (5, 30, 90, None):
        try:
            r = requests.get(API + path, params=params, timeout=60,
                             headers={"X-API-Key": os.environ["OPENAQ_API_KEY"]})
        except (requests.ConnectionError, requests.Timeout):
            if wait is None:
                raise
        else:
            if r.status_code not in (429, 500, 502, 503, 504) or wait is None:
                r.raise_for_status()
                time.sleep(1.1)                  # stay under the free rate limit
                return r.json()["results"]
        time.sleep(wait)

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def base(s):
    """Name without the agency suffix."""
    return norm(re.sub(r"\s*-\s*[A-Za-z]+\s*$", "", s))

def unique(pairs):
    seen = {}
    for k, v in pairs:
        seen[k] = None if k in seen else v
    return {k: v for k, v in seen.items() if v is not None}

def matcher(stations):
    """Full name (with agency) first; agency-free only when that is unambiguous."""
    rows = list(stations.itertuples(index=False))
    full = unique((norm(r.name), r) for r in rows)
    short = unique((base(r.name), r) for r in rows)
    def match(name):
        if norm(name) in full:
            return full[norm(name)]
        if norm(name) == base(name):          # the API name carries no agency
            return short.get(base(name))
        return None
    return match

def openaq_history(stations):
    """Last 20 complete days for stations matched to CPCB names."""
    locs, page = [], 1
    while True:
        batch = api("/locations", iso="IN", limit=1000, page=page)
        locs += batch
        if len(batch) < 1000:
            break
        page += 1
    match = matcher(stations)
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    rows, seen, failed = [], set(), []
    # shows whether a data lag is in the source or in OpenAQ's daily roll-up
    last = sorted((l.get("datetimeLast") or {}).get("utc", "")[:10] for l in locs if match(l["name"]))
    if last:
        print(f"OpenAQ stations last reported: newest {last[-1]}, median {last[len(last) // 2]}")
    # newest first: OpenAQ keeps dead duplicates of many stations
    locs.sort(key=lambda l: (l.get("datetimeLast") or {}).get("utc", ""), reverse=True)
    for loc in locs:
        st = match(loc["name"])
        if st is None or st.station in seen:
            continue
        series = {}
        try:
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
        except requests.RequestException as e:
            code = getattr(e.response, "status_code", None)
            if code in (401, 403):               # a bad key fails every station: stop
                raise
            failed.append(st.name)               # a duplicate listing may still work
            continue
        seen.add(st.station)
        for day, v in series.items():
            rows.append(dict(station=st.station, name=st.name, city=st.city, state=st.state,
                             date=day, pm25=v.get("pm25", np.nan), pm10=v.get("pm10", np.nan)))
    lost = set(failed) - {r["name"] for r in rows}
    print(f"Matched {len(seen)} of {len(stations)} CPCB stations on OpenAQ; {len(lost)} failed")
    if len(lost) > 0.1 * (len(seen) + len(lost)):
        raise SystemExit("More than 10% of stations failed. Not publishing a partial forecast.")
    if not rows:
        raise SystemExit("No OpenAQ data matched. Check the city name and the station matching.")
    return pd.DataFrame(rows)

def predict(d, origin, models, wx=None):
    """One row per station and horizon. A weather model skips stations without weather."""
    meta = json.loads((models / "meta.json").read_text())
    out = []
    for h in HORIZONS:
        r = meta["results"][f"day+{h}"]
        x = frame(d, h, wx)
        x = x[(x.date == origin) & x.lag0.notna()]
        if meta["weather"]:
            x = x[x[WX_REQUIRED].notna().all(axis=1)]
        if x.empty:
            continue
        model = lgb.Booster(model_file=str(models / f"h{h}.txt"))
        z = x.lag0 + model.predict(x[meta["columns"]])
        lo, hi = r["interval"]
        pm = np.expm1(z).clip(0)
        out.append(x[["station", "city", "name", "target_date"]].assign(
            pm25=pm.round(1), low=np.expm1(z + lo).clip(0).round(1),
            high=np.expm1(z + hi).round(1), sub_index=sub_index(pm).round(),
            category=category(pm), early_warning=np.asarray(pm) >= r["alert_threshold"]))
    return pd.concat(out, ignore_index=True) if out else None

def combine(base, weather_rows):
    """Weather forecast where there is one. pm25_base is kept so both can be scored later."""
    res = base.assign(model="base", pm25_base=base.pm25)
    if weather_rows is None:
        return res
    key = ["station", "target_date"]
    better = weather_rows.assign(model="weather").merge(res[key + ["pm25_base"]], on=key)
    used = res.set_index(key).index.isin(better.set_index(key).index)
    return pd.concat([better, res[~used]], ignore_index=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download the CPCB file again")
    ap.add_argument("--allow-stale", action="store_true", help="forecast from old data (demo)")
    a = ap.parse_args()
    hist = load_history(a.refresh)
    if a.city:
        states = hist[hist.city.str.lower() == a.city.lower()].state.unique()
        if len(states) == 0:
            raise SystemExit(f"Unknown city: {a.city}")
        hist = hist[hist.state.isin(states)]
    stations = hist[["station", "name", "city", "state"]].drop_duplicates("station")
    if a.offline:
        recent = hist[hist.date > hist.date.max() - pd.Timedelta(days=30)]
    else:
        recent = openaq_history(stations)
    d = features(clean(recent))
    origin = d[d.pm25.notna()].date.max()
    age = age_days(origin)
    print(f"Latest data: {origin.date()} ({age} days old)")
    if age > 2:
        if not a.allow_stale:
            raise SystemExit("Data is stale. Use --refresh, run live, or pass --allow-stale for a demo.")
        print("WARNING: STALE DATA. These target dates are not a current forecast.")
    base = predict(d, origin, ROOT / "models")
    if base is None:
        raise SystemExit("Nothing to forecast: no station had complete inputs.")

    better = None
    if not (a.offline or a.no_weather):
        import weather
        pairs = d[d.city.isin(WEATHER_CITIES)][["city", "state"]].drop_duplicates()
        try:
            wx = weather.live(pairs.itertuples(index=False))
            better = predict(d, origin, ROOT / "models/weather", wx)
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"::warning title=Weather missing::{type(e).__name__}; using the no-weather model")
    res = combine(base, better)
    if a.city:
        res = res[res.city.str.lower() == a.city.lower()]
    res = res.sort_values(["city", "name", "station", "target_date"])
    res.to_csv(ROOT / "reports/forecast.csv", index=False)
    info = dict(origin=str(origin.date()), total=int(len(stations)),
                forecast=int(res.station.nunique()),
                weather=int(res[res.model == "weather"].station.nunique()))
    (ROOT / "reports/coverage.json").write_text(json.dumps(info))
    print(info)

if __name__ == "__main__":
    main()
