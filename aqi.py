"""Multi-pollutant CPCB AQI forecasting.
python aqi.py build      hourly file -> data/aqi_daily.parquet
python aqi.py evaluate   walk-forward folds 2023-2025, then 2026 (resumable)
python aqi.py report     selection on 2025, then the other years
python aqi.py check      compare with CPCB official AQI
python aqi.py forecast [--city Delhi] [--allow-stale]
"""
import argparse, json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import pyarrow.parquet as pq
from core import ROOT, HORIZONS, age_days

BASE_URL = "https://github.com/Vonter/india-cpcb-aqi/releases/download/dataset/"
INDEX = [0, 50, 100, 200, 300, 400, 500]
# name: (column, upper limit for valid data, concentration at each INDEX point)
P = {"pm25": ("PM2.5 (µg/m³)", 1000, [0, 30, 60, 90, 120, 250, 380]),
     "pm10": ("PM10 (µg/m³)", 2000, [0, 50, 100, 250, 350, 430, 510]),
     "no2": ("NO2 (µg/m³)", 1000, [0, 40, 80, 180, 280, 400, 520]),
     "so2": ("SO2 (µg/m³)", 2100, [0, 40, 80, 380, 800, 1600, 2100]),
     "nh3": ("NH3 (µg/m³)", 2400, [0, 200, 400, 800, 1200, 1800, 2400]),
     "co": ("CO (mg/m³)", 50, [0, 1, 2, 10, 17, 34, 46]),
     "o3": ("Ozone (µg/m³)", 1000, [0, 50, 100, 168, 208, 748, 1000])}
ROLL = ("co", "o3")                       # daily max of 8-hour means
ID = ["station", "name", "city", "state"]
NAMES = np.array(["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"])
DAILY, OUT = ROOT / "data/aqi_daily.parquet", ROOT / "models/aqi"

def sub(p, conc):
    return np.interp(conc, P[p][2], INDEX)

def overall(t):
    """AQI from a table of daily concentrations: 3+ pollutants, at least one PM."""
    s = np.column_stack([np.where(t[p].notna(), sub(p, t[p]), np.nan) for p in P])
    valid = (np.isfinite(s).sum(1) >= 3) & (t.pm25.notna() | t.pm10.notna()).to_numpy()
    return np.where(valid, np.round(np.fmax.reduce(s, axis=1)), np.nan)

def daily_from_hourly(h):
    """h: station, time (IST wall clock), one column per pollutant."""
    h = h.sort_values(["station", "time"]).reset_index(drop=True)
    h["date"] = h.time.dt.normalize()
    for p in ROLL:
        r = h.groupby("station", sort=False).rolling("8h", on="time", min_periods=6)[p].mean()
        h[p + "8"] = r.to_numpy()
    g = h.groupby(["station", "date"], sort=False)
    mean, count = g[list(P)].mean(), g[list(P)].count()
    d = mean.where(count >= 16)
    for p in ROLL:
        d[p] = g[p + "8"].max().where(count[p] >= 16)
    return d.reset_index()

def build(start=2019):
    path = ROOT / "data/hourly.parquet"
    if not path.exists():
        import urllib.request
        part = path.with_suffix(".part")          # an interrupted download is not reused
        urllib.request.urlretrieve(BASE_URL + "cpcb-hourly-air-quality.parquet", part)
        part.replace(path)
    tz = pq.ParquetFile(path).schema_arrow.field("Timestamp").type.tz
    cols = ["Station ID", "Station Name", "City", "State", "Timestamp"] + [v[0] for v in P.values()]
    days, info = [], []
    for y in range(start, pd.Timestamp.today().year + 1):
        h = pd.read_parquet(path, columns=cols, filters=[
            ("Timestamp", ">=", pd.Timestamp(f"{y}-01-01", tz=tz)),
            ("Timestamp", "<", pd.Timestamp(f"{y + 1}-01-01", tz=tz))])
        if h.empty:
            continue
        h = h.rename(columns={"Station ID": "station", "Station Name": "name", "City": "city",
                              "State": "state", **{v[0]: k for k, v in P.items()}})
        info.append(h[ID].drop_duplicates("station"))
        # the file labels these UTC, but solar radiation peaks at 12h: they are IST
        h["time"] = h.Timestamp.dt.tz_localize(None)
        for p, (_, top, _) in P.items():
            h[p] = h[p].where((h[p] > 0) & (h[p] < top)).astype("float32")
        days.append(daily_from_hourly(h[["station", "time", *P]]))
        print(y, len(days[-1]), flush=True)
    d = pd.concat(days).merge(pd.concat(info).drop_duplicates("station", keep="last"), on="station")
    d.to_parquet(DAILY)

def table():
    """One row per station per calendar day, with features shared by all models."""
    d = pd.read_parquet(DAILY).sort_values(["station", "date"])
    full = pd.concat([s.set_index("date").asfreq("D").assign(**{c: s[c].iloc[0] for c in ID}).reset_index()
                      for _, s in d.groupby("station", sort=False)], ignore_index=True)
    g = full.groupby("station", sort=False)
    for p in P:                                  # stuck sensor, past-only
        full.loc[(full[p] == g[p].shift(1)) & (full[p] == g[p].shift(2)), p] = np.nan
    full["aqi"] = overall(full)
    for p in P:
        full["now_" + p] = np.log1p(full[p])
    full["now_aqi"] = np.log1p(full.aqi)
    return full

def frame(full, v, h):
    """Supervised table for series v (a pollutant or 'aqi') at horizon h."""
    g = full.groupby("station", sort=False)[v]
    x = full[ID + ["date"] + ["now_" + c for c in [*P, "aqi"]]].copy()
    x["today"], x["y"] = full[v], g.shift(-h)
    x["lag0"] = np.log1p(full[v])
    for k in (1, 2, 6):
        x[f"lag{k}"] = np.log1p(g.shift(k))
    for w in (3, 7, 14):
        x[f"mean{w}"] = np.log1p(g.transform(lambda s: s.rolling(w, min_periods=2).mean()))
    x["anom"] = x.lag0 - x.mean14
    x["city_now"] = x.groupby(["city", "date"]).lag0.transform("mean")
    x["state_now"] = x.groupby(["state", "date"]).lag0.transform("mean")
    x["target_date"] = x.date + pd.Timedelta(days=h)
    doy = x.target_date.dt.dayofyear * 2 * np.pi / 365.25
    x["sin"], x["cos"], x["dow"] = np.sin(doy), np.cos(doy), x.target_date.dt.dayofweek
    return x

COLS = (["lag0", "lag1", "lag2", "lag6", "mean3", "mean7", "mean14", "anom", "city_now",
         "state_now", "sin", "cos", "dow"] + ["now_" + c for c in [*P, "aqi"]])

def fit(tr, va, label, objective):
    return lgb.train(dict(objective=objective, learning_rate=0.08, num_leaves=63,
                          min_data_in_leaf=300, feature_fraction=0.8, lambda_l2=5,
                          seed=42, verbosity=-1),
                     lgb.Dataset(tr[COLS], tr[label]), 600,
                     valid_sets=[lgb.Dataset(va[COLS], va[label])],
                     callbacks=[lgb.early_stopping(40, verbose=False)])

def ridge(tr, va, te, alpha=10.0):
    mu, sd = tr[COLS].mean(), tr[COLS].std().replace(0, 1)
    z = lambda x: np.column_stack([np.ones(len(x)), ((x[COLS] - mu) / sd).fillna(0).to_numpy(float)])
    A = z(tr)
    pen = alpha * np.eye(A.shape[1]); pen[0, 0] = 0
    w = np.linalg.solve(A.T @ A + pen, A.T @ tr.z.to_numpy(float))
    return [np.expm1(x.lag0.to_numpy(float) + z(x) @ w) for x in (va, te)]

def cut(y, score, grid):
    bad = y > 200
    f1 = [2 * (bad & (score >= t)).sum() / max(bad.sum() + (score >= t).sum(), 1) for t in grid]
    return float(grid[int(np.argmax(f1))])

def measure(te, score, threshold, value=None):
    bad, flag, new = te.y.to_numpy() > 200, score >= threshold, te.today.to_numpy() <= 200
    hit, on = (bad & flag).sum(), (bad & flag & new).sum()
    r = dict(recall=hit / max(bad.sum(), 1), precision=hit / max(flag.sum(), 1),
             f1=2 * hit / max(bad.sum() + flag.sum(), 1),
             onset_recall=on / max((bad & new).sum(), 1),
             onset_precision=on / max((flag & new).sum(), 1), threshold=threshold)
    if value is not None:
        r["mae"] = float(np.abs(te.y.to_numpy() - value).mean())
    return {k: float(v) for k, v in r.items()}

def split(x, year):
    x = x.dropna(subset=["y", "lag0"]).copy()
    x["z"] = np.log1p(x.y) - x.lag0
    return (x[x.target_date < f"{year - 1}-01-01"],
            x[(x.date >= f"{year - 1}-01-01") & (x.target_date < f"{year}-01-01")],
            x[(x.date >= f"{year}-01-01") & (x.date < f"{year + 1}-01-01")])

def interval(va, te, pv, pt):
    """80% range from validation-year errors in log space, and its coverage on the test year."""
    lo, hi = (np.log1p(va.y) - np.log1p(pv)).quantile([.1, .9])
    err = np.log1p(te.y) - np.log1p(pt)
    inside = (err >= lo) & (err <= hi)
    return {"interval": [float(lo), float(hi)], "coverage": float(inside.mean()),
            "coverage_poor_days": float(inside[te.y > 200].mean())}

def week_mean(x):
    return np.expm1(x.mean7.fillna(x.lag0)).to_numpy()

def watch_cut(va, pv, threshold):
    """Lower model threshold flagging as many validation days as alert + 7-day-mean rule."""
    share = ((pv >= threshold) | (week_mean(va) > 200)).mean()
    return float(np.quantile(pv, 1 - share))

def watch_stats(va, te, pv, pt, threshold, week):
    """Compares two watch rules: 7-day mean over 200, or a lower model threshold (set on va)."""
    bad, new = te.y.to_numpy() > 200, te.today.to_numpy() <= 200
    alert = pt >= threshold
    watch = ~alert & (week > 200)
    either = alert | watch
    lower = pt >= watch_cut(va, pv, threshold)
    out = {}
    for name, flag in (("alert", alert), ("alert_or_watch", either), ("watch_only", watch),
                       ("alert_or_model_watch", lower)):
        out[name] = dict(flagged=float(flag.mean()),
                         recall=float((bad & flag).sum() / max(bad.sum(), 1)),
                         precision=float((bad & flag).sum() / max(flag.sum(), 1)),
                         onset_recall=float((bad & flag & new).sum() / max((bad & new).sum(), 1)),
                         onset_precision=float((bad & flag & new).sum() / max((flag & new).sum(), 1)))
    return out

def run_fold(full, h, year):
    tr, va, te = split(frame(full, "aqi", h), year)
    grid = np.arange(150, 231, 1.0)
    res, keep = {}, year == 2026
    def add(name, pv, pt):
        pv, pt = np.clip(pv, 0, 500), np.clip(pt, 0, 500)
        res[name] = measure(te, pt, cut(va.y.to_numpy(), pv, grid), pt)

    add("persistence", va.today.to_numpy(), te.today.to_numpy())
    mean7 = lambda x: np.expm1(x.mean7.fillna(x.lag0)).to_numpy()
    add("mean7", mean7(va), mean7(te))
    add("ridge", *ridge(tr, va, te))
    direct = fit(tr, va, "z", "l1")
    pv, pt = [np.clip(np.expm1(x.lag0 + direct.predict(x[COLS])).to_numpy(), 0, 500) for x in (va, te)]
    add("lgbm_direct", pv, pt)
    res["lgbm_direct"].update(interval(va, te, pv, pt))
    res["lgbm_direct"]["watch_threshold"] = watch_cut(va, pv, res["lgbm_direct"]["threshold"])
    extra = watch_stats(va, te, pv, pt, res["lgbm_direct"]["threshold"], week_mean(te))
    (ROOT / f"reports/watch_{year}_h{h}.json").write_text(json.dumps(extra, indent=1))

    tr2, va2 = tr.assign(bad=tr.y > 200), va.assign(bad=va.y > 200)
    clf = fit(tr2, va2, "bad", "binary")
    pv, pt = clf.predict(va[COLS]), clf.predict(te[COLS])
    res["classifier"] = measure(te, pt, cut(va.y.to_numpy(), pv, np.arange(0.1, 0.8, 0.01)))

    subs = {"va": [], "te": []}
    for p in P:
        x = frame(full, p, h)
        ptr, pva, _ = split(x, year)
        model = fit(ptr, pva, "z", "l1")
        for key, rows in (("va", va), ("te", te)):
            # same station-days as the AQI rows; a pollutant missing today is skipped
            r = x.loc[rows.index]
            pred = np.expm1(r.lag0 + model.predict(r[COLS])).clip(0)
            subs[key].append(np.where(r.lag0.notna(), sub(p, pred), np.nan))
        if keep:
            model.save_model(OUT / f"{p}_h{h}.txt")
    add("lgbm_pollutant_max", *[np.fmax.reduce(np.column_stack(subs[k]), axis=1) for k in ("va", "te")])
    if keep:
        direct.save_model(OUT / f"direct_h{h}.txt")
        clf.save_model(OUT / f"clf_h{h}.txt")
        imp = pd.Series(direct.feature_importance("gain"), COLS).sort_values(ascending=False)
        (imp / imp.sum()).to_csv(ROOT / f"reports/importance_h{h}.csv", header=["gain_share"])
    return res

def evaluate(budget):
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    full, start, longest = table(), time.time(), 0
    for year in (2025, 2024, 2023, 2026):
        for h in HORIZONS:
            path = ROOT / f"reports/aqi_{year}_h{h}.json"
            if path.exists():
                continue
            if time.time() - start + longest > budget:
                print("time budget reached, run again"); return
            t = time.time()
            path.write_text(json.dumps(run_fold(full, h, year), indent=1))
            longest = max(longest, time.time() - t)
            print(year, h, f"{time.time() - t:.0f}s", flush=True)
    print("all folds done")

def results():
    return {(y, h): json.loads((ROOT / f"reports/aqi_{y}_h{h}.json").read_text())
            for y in (2023, 2024, 2025, 2026) for h in HORIZONS}

def chosen(res):
    """Rule fixed in advance: highest Poor-or-worse F1 on 2025, averaged over horizons."""
    f1 = {m: np.mean([res[2025, h][m]["f1"] for h in HORIZONS]) for m in res[2025, 1]}
    value = min((m for m in f1 if m != "classifier"),
                key=lambda m: np.mean([res[2025, h][m]["mae"] for h in HORIZONS]))
    return max(f1, key=f1.get), value

def report():
    res = results()
    for (y, h), r in res.items():
        print(f"\n{y} day+{h}")
        print(pd.DataFrame(r).T.round(3).to_string())
    print("\nchosen on 2025 (alert model, value model):", chosen(res))

def check():
    """My calendar-day AQI against CPCB's official 4 p.m. AQI, same station and date."""
    path = ROOT / "data/official.parquet"
    if not path.exists():
        pd.read_parquet(BASE_URL + "cpcb-daily-station-aqi.parquet").to_parquet(path)
    o = pd.read_parquet(path).rename(columns={"Station ID": "station", "16:00:00": "official"})
    o["date"] = pd.to_datetime(o.Date).dt.tz_localize(None).dt.normalize()
    m = table()[["station", "date", "aqi"]].merge(o[["station", "date", "official"]]).dropna()
    cat = lambda v: np.searchsorted(INDEX[1:-1], v)
    print(f"n={len(m)} corr={m.aqi.corr(m.official):.3f} mae={(m.aqi - m.official).abs().mean():.1f} "
          f"same_category={(cat(m.aqi) == cat(m.official)).mean():.3f} "
          f"poor_or_worse_agreement={((m.aqi > 200) == (m.official > 200)).mean():.3f} "
          f"bias={(m.aqi - m.official).mean():.1f}")

def forecast(city, allow_stale):
    full = table()
    origin = full[full.aqi.notna()].date.max()
    print(f"Latest data: {origin.date()} ({age_days(origin)} days old)")
    if age_days(origin) > 2:
        if not allow_stale:
            raise SystemExit("Data is stale. Rebuild from a new download, or pass --allow-stale.")
        print("WARNING: STALE DATA. This is a demo, not a current forecast.")
    res = results()
    alert_model, value_model = chosen(res)
    saved = {"lgbm_direct": "direct", "lgbm_pollutant_max": None, "classifier": "clf"}
    if alert_model not in saved or value_model not in saved:
        raise SystemExit(f"Chosen models {alert_model}/{value_model} are baselines; no saved model.")
    out = []
    for h in HORIZONS:
        base = frame(full, "aqi", h)
        rows = base[(base.date == origin) & base.lag0.notna()]
        def predict(kind):
            if kind == "classifier":
                return lgb.Booster(model_file=str(OUT / f"clf_h{h}.txt")).predict(rows[COLS])
            if kind == "lgbm_direct":
                m = lgb.Booster(model_file=str(OUT / f"direct_h{h}.txt"))
                return np.clip(np.expm1(rows.lag0 + m.predict(rows[COLS])).to_numpy(), 0, 500)
            parts = []
            for p in P:
                r = frame(full, p, h).loc[rows.index]
                m = lgb.Booster(model_file=str(OUT / f"{p}_h{h}.txt"))
                c = np.expm1(r.lag0 + m.predict(r[COLS])).clip(0)
                parts.append(np.where(r.lag0.notna(), sub(p, c), np.nan))
            return np.fmax.reduce(np.column_stack(parts), axis=1)
        value, score = predict(value_model), predict(alert_model)
        lo, hi = res[2026, h][value_model]["interval"]
        early = score >= res[2026, h][alert_model]["threshold"]
        low_cut = res[2026, h][value_model]["watch_threshold"]
        parts = []                                  # which pollutant is likely to control the AQI
        for p in P:
            r = frame(full, p, h).loc[rows.index]
            m = lgb.Booster(model_file=str(OUT / f"{p}_h{h}.txt"))
            c = np.expm1(r.lag0 + m.predict(r[COLS])).clip(0)
            parts.append(np.where(r.lag0.notna(), sub(p, c), -1))
        out.append(rows[["city", "name", "target_date"]].assign(
            aqi=value.round(),
            low=np.clip(np.expm1(np.log1p(value) + lo), 0, 500).round(),
            high=np.clip(np.expm1(np.log1p(value) + hi), 0, 500).round(),
            category=NAMES[np.searchsorted(INDEX[1:-1], value.round())],
            early_warning=early, watch=~early & (score >= low_cut),
            likely_driver=np.array(list(P))[np.column_stack(parts).argmax(1)]))
    total = full.station.nunique()
    print(f"{len(out[0])} of {total} stations have a valid AQI on {origin.date()}; the rest are left out.")
    out = pd.concat(out).sort_values(["city", "name", "target_date"])
    if city:
        out = out[out.city.str.lower() == city.lower()]
        print(f"{city}: {out.name.nunique()} stations")
    out.to_csv(ROOT / "reports/aqi_forecast.csv", index=False)
    print(out.head(12).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "evaluate", "report", "check", "forecast"])
    ap.add_argument("--city")
    ap.add_argument("--allow-stale", action="store_true")
    ap.add_argument("--budget", type=float, default=1e9, help="seconds; evaluate resumes")
    a = ap.parse_args()
    if a.cmd == "build": build()
    elif a.cmd == "evaluate": evaluate(a.budget)
    elif a.cmd == "report": report()
    elif a.cmd == "check": check()
    else: forecast(a.city, a.allow_stale)
