"""Current AQI per station from data.gov.in (CPCB real-time feed).  Needs DATA_GOV_API_KEY.

The feed's pollutant values are read as AQI SUB-INDICES, not concentrations (reported by other
users of the feed; the dataset does not document it). A CO check stops the run if that looks wrong."""
import os, sys, time
import pandas as pd
import requests
from core import ROOT

URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
OUT = ROOT / "reports/current_aqi.csv"
NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

def fetch(key):
    rows, offset = [], 0
    while True:
        for wait in (5, 30, None):
            try:
                r = requests.get(URL, timeout=60, params={
                    "api-key": key, "format": "json", "limit": 1000, "offset": offset})
                r.raise_for_status()
                js = r.json()
                break
            except (requests.RequestException, ValueError) as e:
                if wait is None:          # never print the URL: it holds the key
                    raise SystemExit(f"data.gov.in failed: {type(e).__name__}")
                time.sleep(wait)
        batch = js.get("records", [])
        rows += batch
        offset += len(batch)
        if not batch or offset >= int(js.get("total", 0)):
            return rows

def current_aqi(records, now):
    d = pd.DataFrame(records)
    value = "avg_value" if "avg_value" in d else "pollutant_avg"
    d["value"] = pd.to_numeric(d[value], errors="coerce")
    d["updated"] = pd.to_datetime(d.last_update, format="%d-%m-%Y %H:%M:%S", errors="coerce")
    d = d[d.value.between(0, 500) & (now - d.updated <= pd.Timedelta(hours=6))]
    co = d[d.pollutant_id == "CO"].value
    if len(co) and co.median() < 5:
        raise SystemExit("CO values look like concentrations, not sub-indices. Not publishing.")
    out = []
    for (state, city, station), g in d.groupby(["state", "city", "station"]):
        have = set(g.pollutant_id)
        if len(have) < 3 or not have & {"PM2.5", "PM10"}:
            continue
        worst = g.loc[g.value.idxmax()]
        aqi = round(worst.value)
        out.append(dict(city=city, station=station, aqi=aqi,
                        category=NAMES[sum(aqi > t for t in (50, 100, 200, 300, 400))],
                        main_pollutant=worst.pollutant_id,
                        updated=g.updated.max().strftime("%d %b %H:%M")))
    return pd.DataFrame(out)

if __name__ == "__main__":
    key = os.environ.get("DATA_GOV_API_KEY")
    if not key:
        print("DATA_GOV_API_KEY is not set: skipping current AQI.")
        sys.exit(0)
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    table = current_aqi(fetch(key), now)
    if table.empty:
        raise SystemExit("No station had a recent, valid AQI.")
    table.sort_values(["city", "station"]).to_csv(OUT, index=False)
    print(len(table), "stations with a current AQI")
