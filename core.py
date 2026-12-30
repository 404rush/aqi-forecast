"""Shared loading, cleaning and features. Training and live use the SAME code."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
for folder in ("data", "models", "reports"):      # a fresh clone has no data/
    (ROOT / folder).mkdir(exist_ok=True)
URL = "https://github.com/Vonter/india-cpcb-aqi/releases/latest/download/cpcb-daily-air-quality.parquet"
HORIZONS = (1, 2, 3)
WX = ["temp", "rh", "wind", "u", "v", "rain", "blh"]
# CPCB PM2.5 24h breakpoints -> sub-index
CONC = [0, 30, 60, 90, 120, 250, 380]
INDEX = [0, 50, 100, 200, 300, 400, 500]
NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

def sub_index(pm):
    return np.interp(pm, CONC, INDEX)

def category(pm):
    return np.array(NAMES)[np.searchsorted(CONC[1:-1], np.round(pm), side="left")]

def is_poor(pm):
    """Poor or worse, rounded the same way as category()."""
    return np.round(pm) > 90

def age_days(date):
    return (pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize() - date).days

def load_history(refresh=False):
    path = ROOT / "data/cpcb_daily.parquet"
    if refresh or not path.exists():
        path.parent.mkdir(exist_ok=True)
        pd.read_parquet(URL).to_parquet(path)
    d = pd.read_parquet(path).rename(columns={
        "Station ID": "station", "City": "city", "State": "state",
        "Station Name": "name", "PM2.5 (µg/m³)": "pm25", "PM10 (µg/m³)": "pm10"})
    d["date"] = d["Timestamp"].dt.tz_localize(None).dt.normalize()
    return d[["station", "name", "city", "state", "date", "pm25", "pm10"]]

def clean(d):
    """One row per station per calendar day, so shift(n) really means n days."""
    d = d.sort_values(["station", "date"]).copy()
    d.loc[(d.pm25 <= 0) | (d.pm25 >= 999), "pm25"] = np.nan
    d.loc[(d.pm10 <= 0) | (d.pm10 >= 1999), "pm10"] = np.nan
    # stuck sensor: third and later identical reading in a row (past-only check)
    g = d.groupby("station").pm25
    d.loc[(d.pm25 == g.shift(1)) & (d.pm25 == g.shift(2)), "pm25"] = np.nan
    out = []
    for sid, s in d.groupby("station", sort=False):
        s = s.set_index("date").asfreq("D")
        s[["station", "name", "city", "state"]] = s[["station", "name", "city", "state"]].ffill()
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True)

def features(d):
    """Everything here is known at the end of the origin day `date`."""
    d = d.copy()
    g = d.groupby("station", sort=False)
    for lag in (0, 1, 2, 6):
        d[f"lag{lag}"] = np.log1p(g.pm25.shift(lag))
    for w in (3, 7, 14):
        d[f"mean{w}"] = np.log1p(g.pm25.transform(lambda s: s.rolling(w, min_periods=2).mean()))
    d["anom"] = d.lag0 - d.mean14
    d["pm10"] = np.log1p(d.pm10)
    d["city_now"] = d.groupby(["city", "date"]).lag0.transform("mean")
    d["state_now"] = d.groupby(["state", "date"]).lag0.transform("mean")
    d["city_gap"] = d.lag0 - d.city_now
    return d

def frame(d, h, weather=None):
    """Turn the series into a supervised table: features at t, label at t+h."""
    x = d.copy()
    x["target_date"] = x.date + pd.Timedelta(days=h)
    x["y"] = x.groupby("station", sort=False).pm25.shift(-h)
    doy = x.target_date.dt.dayofyear * 2 * np.pi / 365.25
    x["sin"], x["cos"] = np.sin(doy), np.cos(doy)
    x["dow"] = x.target_date.dt.dayofweek
    if weather is not None:
        for key, prefix in (("date", "now_"), ("target_date", "tgt_")):
            w = weather.rename(columns={"date": key, **{c: prefix + c for c in WX}})
            x = x.merge(w, on=["city", "state", key], how="left", validate="m:1")
    return x

# the cities the weather models were trained and tested on (see .github/workflows/weather.yml)
WEATHER_CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru", "Hyderabad", "Pune",
                  "Ahmedabad", "Lucknow", "Patna", "Kanpur", "Jaipur", "Gurugram", "Noida",
                  "Ghaziabad", "Faridabad", "Chandigarh", "Amritsar", "Ludhiana", "Agra", "Varanasi"]

WX_REQUIRED = ["now_wind", "tgt_wind", "now_blh", "tgt_blh"]

BASE = ["lag0", "lag1", "lag2", "lag6", "mean3", "mean7", "mean14", "anom", "pm10",
        "city_now", "state_now", "city_gap", "sin", "cos", "dow"]

def columns(weather):
    return BASE + ([p + c for p in ("now_", "tgt_") for c in WX] if weather else [])
