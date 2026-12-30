"""Scores logged forecasts against CPCB values published later. A clean test: nobody had seen them.
git clone -b forecast-log https://github.com/404rush/aqi-forecast ../forecast-log
python score.py ../forecast-log/log"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from core import is_poor, load_history

def join(folder, truth):
    """Each file is named for its issue date. Rows for dates before it are not forecasts."""
    key = "station"
    truth = truth.dropna(subset=["pm25"])[[key, "date", "pm25"]].drop_duplicates([key, "date"])
    out = []
    for path in sorted(Path(folder).glob("*.csv")):
        f = pd.read_csv(path, parse_dates=["target_date"])
        if key not in f:
            print("skipped (old format):", path.name)
            continue
        issued = pd.Timestamp(path.stem)
        origin = f.target_date.min() - pd.Timedelta(days=1)
        f = f[f.target_date >= issued].assign(lead=lambda x: (x.target_date - issued).dt.days)
        f = f.merge(truth.rename(columns={"date": "target_date", "pm25": "actual"}), on=[key, "target_date"])
        last = truth[truth.date == origin][[key, "pm25"]].rename(columns={"pm25": "persistence"})
        out.append(f.merge(last, on=key))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

def summary(x):
    rows = []
    for lead, g in x.groupby("lead"):
        bad, flag, w = is_poor(g.actual), g.early_warning.astype(bool), g.model == "weather"
        hit = (bad & flag).sum()
        rows.append(dict(days_after_issue=lead, n=len(g), mae=np.abs(g.actual - g.pm25).mean(),
                         mae_persistence=np.abs(g.actual - g.persistence).mean(),
                         recall=hit / max(bad.sum(), 1), precision=hit / max(flag.sum(), 1),
                         weather_n=int(w.sum()), mae_weather=np.abs(g.actual - g.pm25)[w].mean(),
                         mae_base_same_rows=np.abs(g.actual - g.pm25_base)[w].mean()))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    x = join(sys.argv[1], load_history(refresh=True))
    if x.empty:
        raise SystemExit("Nothing to score yet: CPCB has not published values for the logged dates.")
    print(summary(x).round(2).to_string(index=False))
