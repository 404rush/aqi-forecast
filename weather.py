"""Open-Meteo weather per city.  python weather.py --cities Delhi Mumbai   (or no args = all)
History comes from the Historical FORECAST API, so train and live see the same kind of data."""
import argparse, time
import numpy as np
import pandas as pd
import requests
from core import ROOT, load_history

HOURLY = ("temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
          "precipitation,boundary_layer_height")

def get(url, **params):
    for wait in (5, 30, 90, None):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code != 429 or wait is None:
            r.raise_for_status()
            return r.json()
        time.sleep(wait)

def locate(city, state):
    hits = get("https://geocoding-api.open-meteo.com/v1/search", name=city,
               countryCode="IN", count=10).get("results", [])
    same = [h for h in hits if h.get("admin1", "").lower() == state.lower()]
    best = (same or hits or [None])[0]
    return None if best is None else (best["latitude"], best["longitude"])

def daily(js):
    h = pd.DataFrame(js["hourly"])
    rad = np.deg2rad(h.wind_direction_10m)
    h["u"] = -h.wind_speed_10m * np.sin(rad)
    h["v"] = -h.wind_speed_10m * np.cos(rad)
    h["date"] = pd.to_datetime(h.time).dt.normalize()
    return h.groupby("date", as_index=False).agg(
        temp=("temperature_2m", "mean"), rh=("relative_humidity_2m", "mean"),
        wind=("wind_speed_10m", "mean"), u=("u", "mean"), v=("v", "mean"),
        rain=("precipitation", "sum"), blh=("boundary_layer_height", "mean"))

def fetch(pairs, url, **params):
    out = []
    for city, state in pairs:
        try:
            pos = locate(city, state)
            if pos is None:
                print("no coordinates:", city); continue
            js = get(url, latitude=pos[0], longitude=pos[1], hourly=HOURLY,
                     timezone="Asia/Kolkata", **params)
            out.append(daily(js).assign(city=city, state=state))
        except requests.RequestException as e:
            print("skipped", city, e)
        time.sleep(1)
    return pd.concat(out, ignore_index=True)

def live(pairs):
    return fetch(pairs, "https://api.open-meteo.com/v1/forecast", past_days=2, forecast_days=5)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="*")
    ap.add_argument("--start", default="2022-01-01")
    a = ap.parse_args()
    h = load_history()
    pairs = h[["city", "state"]].drop_duplicates()
    if a.cities:
        pairs = pairs[pairs.city.isin(a.cities)]
    end = str((pd.Timestamp.today() - pd.Timedelta(days=2)).date())
    w = fetch(pairs.itertuples(index=False),
              "https://historical-forecast-api.open-meteo.com/v1/forecast",
              start_date=a.start, end_date=end)
    w.to_parquet(ROOT / "data/weather.parquet")
    print(len(w), "city-days saved")
