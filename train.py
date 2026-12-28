"""python train.py             base models -> models/
python train.py --weather   weather AND base on identical rows -> models/weather/, models/base_same_rows/"""
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from core import *

VAL, TEST = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")

def scores(y, p, today, threshold=None):
    """threshold=None: alert when the forecast itself is Poor. Onset = today was NOT Poor."""
    y, p, today = np.asarray(y), np.asarray(p), np.asarray(today)
    bad = is_poor(y)
    flag = is_poor(p) if threshold is None else p >= threshold
    new = ~is_poor(today)
    hit, onset = (bad & flag).sum(), (bad & flag & new).sum()
    return dict(mae=np.abs(y - p).mean(), rmse=np.sqrt(((y - p) ** 2).mean()),
                category_acc=(category(y) == category(p)).mean(),
                recall=hit / max(bad.sum(), 1), precision=hit / max(flag.sum(), 1),
                onset_recall=onset / max((bad & new).sum(), 1),
                onset_precision=onset / max((flag & new).sum(), 1))

def best_threshold(y, p):
    """Alert cut-off with the best F1. Call this on validation data only."""
    bad = is_poor(np.asarray(y))
    def f1(t):
        flag = p >= t
        return 2 * (bad & flag).sum() / max(bad.sum() + flag.sum(), 1)
    return float(max(np.arange(60, 105, 0.2), key=f1))

def fit(x, cols, out, h, rounds):
    tr = x[x.target_date < VAL]
    if len(tr) < 1000:
        raise SystemExit(f"Only {len(tr)} training rows. Check that the weather file has all variables.")
    va = x[(x.date >= VAL) & (x.target_date < TEST)]
    te = x[x.date >= TEST]
    model = lgb.train(
        dict(objective="l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5,
             seed=42, verbosity=-1),
        lgb.Dataset(tr[cols], tr.z), rounds,
        valid_sets=[lgb.Dataset(va[cols], va.z)],
        callbacks=[lgb.early_stopping(100, verbose=False)])
    model.save_model(out / f"h{h}.txt")
    z_va = va.lag0 + model.predict(va[cols])
    threshold = best_threshold(va.y, np.expm1(z_va).clip(0))
    lo, hi = (np.log1p(va.y) - z_va).quantile([.1, .9])
    z = te.lag0 + model.predict(te[cols])
    pred, today = np.expm1(z).clip(0), np.expm1(te.lag0)
    r = {"n_train": len(tr), "n_test": len(te), "alert_threshold": threshold,
         "interval": [float(lo), float(hi)],
         "interval_coverage": float(((np.log1p(te.y) >= z + lo) & (np.log1p(te.y) <= z + hi)).mean()),
         # 2025 scores: use these to choose, so that 2026 does not drive changes
         "val_alert": scores(va.y, np.expm1(z_va).clip(0), np.expm1(va.lag0), threshold),
         "model": scores(te.y, pred, today),
         "model_alert": scores(te.y, pred, today, threshold),
         "persistence": scores(te.y, today, today),
         "persistence_alert": scores(te.y, today, today,
                                     best_threshold(va.y, np.expm1(va.lag0))),
         "mean7": scores(te.y, np.expm1(te.mean7.fillna(te.lag0)), today)}
    return r, te[["station", "city", "date", "target_date", "y"]].assign(h=h, pred=pred)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("--rounds", type=int, default=3000)
    a = ap.parse_args()
    d = features(clean(load_history()))
    wx = pd.read_parquet(ROOT / "data/weather.parquet") if a.weather else None
    runs = {"base_same_rows": False, "weather": True} if a.weather else {"": False}
    (ROOT / "reports").mkdir(exist_ok=True)
    for h in HORIZONS:
        x = frame(d, h, wx).dropna(subset=["y", "lag0"])
        if a.weather:          # both runs get exactly these rows
            x = x.dropna(subset=WX_REQUIRED)
        x["z"] = np.log1p(x.y) - x.lag0              # predict the CHANGE from today
        for run, use_wx in runs.items():
            out = ROOT / "models" / run
            out.mkdir(parents=True, exist_ok=True)
            r, preds = fit(x, columns(use_wx), out, h, a.rounds)
            path = out / "meta.json"
            meta = json.loads(path.read_text()) if h > 1 else {
                "weather": use_wx, "columns": columns(use_wx), "results": {}}
            meta["results"][f"day+{h}"] = r
            path.write_text(json.dumps(meta, indent=2, default=float))
            preds.to_csv(ROOT / f"reports/test_{run or 'base'}_h{h}.csv.gz", index=False)
            print(f"{run or 'base'} day+{h} threshold={r['alert_threshold']:.1f} "
                  f"coverage={r['interval_coverage']:.2f}")
            print(pd.DataFrame({k: v for k, v in r.items() if isinstance(v, dict)}).T.round(3).to_string())

if __name__ == "__main__":
    main()
